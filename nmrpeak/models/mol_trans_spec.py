import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from unicore import utils
from unicore.models import ARCH_CONFIG_REGISTRY

from unicore.models import BaseUnicoreModel, register_model, register_model_architecture
from unicore.data import Dictionary
from .unimol import UniMolModel, MolEncoder
from unicore.modules import LayerNorm
from typing import Optional, Dict, Any, List
from .unimol import base_architecture
from unicore.modules import init_bert_params

from transformers import BartConfig, BartModel, BartForConditionalGeneration, BartPreTrainedModel
from transformers import T5Config, T5ForConditionalGeneration


logger = logging.getLogger(__name__)

@register_model("mol_trans_spec")
class MolTransSpecModel(BaseUnicoreModel):
    @staticmethod
    def add_args(parser):
        """Add model-specific arguments to the parser."""
        parser.add_argument(
            "--unimol-pretrained-path",
            type=str,
            default=None,
            help="path to Uni-Mol pretrained weights file (default: None)",
        )
        parser.add_argument(
            "--freeze-unimol",
            action="store_true",
            default=False,
            help="whether to freeze Uni-Mol backbone parameters",
        )

    def __init__(self, args, mol_encoder_dictionary, spec_decoder_dictionary):
        super().__init__()
        self.args = args
        self.mol_encoder_dictionary = mol_encoder_dictionary
        self.spec_decoder_dictionary = spec_decoder_dictionary

        self.mol_encoder = MolEncoder(mol_encoder_dictionary, args.configuration.d_model, args.unimol_pretrained_path, args.freeze_unimol)

        args.configuration.vocab_size = len(spec_decoder_dictionary)
        args.configuration.max_position_embeddings = 256
        if "t5" in args.arch:
            model = T5ForConditionalGeneration(args.configuration)
            self.spec_decoder = model.decoder
            self.final_logits_bias = torch.zeros(1)
        elif "bart" in args.arch:
            model = BartForConditionalGeneration(args.configuration)
            self.spec_decoder = model.model.decoder
            self.final_logits_bias = model.final_logits_bias

        # if not self.args.share_embedding:
        #     self.spec_encoder.embed_tokens = nn.Embedding(len(mol_encoder_dictionary),
        #                                             args.configuration.d_model,
        #                                             mol_encoder_dictionary.pad())
        self.lm_head = model.lm_head
        # self.apply(init_bert_params)

        # self.post_init()

    def forward(self, sample):
        """Forward pass for contrastive learning."""
        # Obtain molecule and spectrum embeddings
        # print("models spec", sample['spec']['src_tokens'].shape)
        # print("models mol_seq", mol_seq['src_tokens'].shape)
        mol_padding_mask = sample['mol_conf']['src_tokens'].ne(self.mol_encoder_dictionary.pad())
        # mol_seq_label = mol_seq['src_tokens'][:, 1:]
        mol_embeddings = self.mol_encoder(sample['mol_conf'])

        spec_input = sample['spec']['src_tokens'][:, :-1]
        decoder_attention_mask = spec_input.ne(self.spec_decoder_dictionary.pad())

        # print(spec_input.shape, decoder_attention_mask.shape, mol_embeddings.shape, padding_mask.shape)
        logits = self.spec_decoder(spec_input, decoder_attention_mask, mol_embeddings, mol_padding_mask, use_cache=False)
        lm_logits = self.lm_head(logits[0])
        lm_logits = lm_logits + self.final_logits_bias.to(lm_logits.device)

        # print(lm_logits.shape)
        return lm_logits


    @torch.no_grad()
    def generate_(self, sample, max_len=160, beam_size=1, temperature=1.0, use_beam_search=False):
        """
        Generates a molecular sequence from a spectrum using greedy or beam search.

        Args:
            test_input (dict): Dictionary containing spectral input tokens.
            max_len (int): Maximum length of the generated sequence.
            beam_size (int): The number of beams for beam search. Ignored if use_beam_search is False.
            temperature (float): Controls the randomness of sampling.
            use_beam_search (bool): If True, use beam search; otherwise, use greedy search.
        
        Returns:
            list: A list of the generated sequences (torch.Tensor).
        """
        src_tokens = sample.get('spec', {}).get('src_tokens')
        if src_tokens is not None:
            targets = [self.decode_sequence(seq) for seq in src_tokens]
        else:
            targets = None
        device = next(self.parameters()).device
        mol_padding_mask = sample['mol_conf']['src_tokens'].ne(self.mol_encoder_dictionary.pad()).to(device)
        batch_size = sample['mol_conf']['src_tokens'].size(0)

        # Encode the spectrum once
        mol_embeddings = self.mol_encoder(sample['mol_conf'])

        if not use_beam_search or beam_size == 1:
            # ----------------- Greedy Search -----------------
            pred_ids = torch.zeros(batch_size, 1, dtype=torch.long, device=device).fill_(self.spec_decoder_dictionary.bos()) # Start with BOS token
            
            for i in range(max_len - 1):
                decoder_attention_mask = pred_ids.ne(self.spec_decoder_dictionary.pad())
                
                pred_output = self.spec_decoder(
                    pred_ids,
                    decoder_attention_mask,
                    mol_embeddings,
                    mol_padding_mask,
                    use_cache=False
                )
                pred_output = self.lm_head(pred_output[0])
                pred_output = pred_output + self.final_logits_bias.to(pred_output.device)

                prob = pred_output[:, -1]
                _, next_word = torch.max(prob, dim=1)
                pred_ids = torch.cat([pred_ids, next_word.reshape(-1, 1)], dim=1)
            
            return [self.decode_sequence(seq) for seq in pred_ids], None, targets

        else:
            # ----------------- Beam Search -----------------
            # Initialization
            pred_ids = torch.zeros(batch_size, 1, dtype=torch.long, device=device).fill_(self.spec_decoder_dictionary.bos())
            decoder_attention_mask = pred_ids.ne(self.spec_decoder_dictionary.pad())       
            pred_output = self.spec_decoder(pred_ids, decoder_attention_mask, mol_embeddings, mol_padding_mask, use_cache=False)
            pred_output = self.lm_head(pred_output[0]) + self.final_logits_bias.to(device)

            log_prob = F.log_softmax(pred_output[:, -1] / temperature, dim=-1)
            # log_prob = torch.log(log_prob)
            topk_scores, topk_indices = log_prob.topk(k=beam_size, dim=-1)
            
            pred_ids = pred_ids.unsqueeze(1).repeat(1, beam_size, 1)
            pred_ids = torch.cat([pred_ids, topk_indices.unsqueeze(-1)], dim=-1)
            beam_scores = topk_scores
            
            final_outputs = [[] for _ in range(batch_size)]

            for i in range(max_len - 2):
                flat_pred_ids = pred_ids.reshape(batch_size * beam_size, -1)
                decoder_attention_mask = flat_pred_ids.ne(self.spec_decoder_dictionary.pad())       

                pred_output = self.spec_decoder(
                    flat_pred_ids,
                    decoder_attention_mask,  
                    mol_embeddings.repeat_interleave(beam_size, dim=0),
                    mol_padding_mask.repeat_interleave(beam_size, dim=0),
                    use_cache=False
                )
                pred_output = self.lm_head(pred_output[0]) + self.final_logits_bias.to(device)
                
                log_prob = F.log_softmax(pred_output[:, -1] / temperature, dim=-1)
                # log_prob = torch.log(log_prob)
                vocab_size = log_prob.size(-1)

                log_prob = log_prob.view(batch_size, beam_size, vocab_size)
                expanded_scores = beam_scores.unsqueeze(-1) + log_prob
                
                topk_scores, topk_indices = torch.topk(expanded_scores.view(batch_size, -1), beam_size, dim=-1)
                
                beam_indices = topk_indices // vocab_size
                word_indices = topk_indices % vocab_size
                
                pred_ids = torch.cat([
                    pred_ids.gather(1, beam_indices.unsqueeze(-1).expand(-1, -1, pred_ids.size(-1))),  
                    word_indices.unsqueeze(-1)  
                ], dim=-1)
                beam_scores = topk_scores
                
                for b in range(batch_size):
                    for j in range(beam_size):
                        if pred_ids[b, j, -1].item() == self.spec_decoder_dictionary.eos():
                            final_outputs[b].append((beam_scores[b, j].item(), pred_ids[b, j].clone()))
                            beam_scores[b, j] = -1e9  # Set score to a very low value to remove from consideration

                if all(len(outputs) >= beam_size for outputs in final_outputs):
                    break
            
            # Post-processing to select the best beams
            for b in range(batch_size):
                if not final_outputs[b]: # If no EOS was found for this batch item
                    best_beam_idx = torch.argmax(beam_scores[b])
                    final_outputs[b] = [(beam_scores[b, best_beam_idx].item(), pred_ids[b, best_beam_idx].clone())]
                else:
                    final_outputs[b] = sorted(final_outputs[b], key=lambda x: x[0], reverse=True)[:beam_size]
            
            return [[self.decode_sequence(output[1]) for output in outputs] for outputs in final_outputs],  [[output[0] for output in outputs] for outputs in final_outputs], targets

    def decode_sequence(self, sequence):

        decoded_tokens = []
        for token_id in sequence:
            if token_id == self.spec_decoder_dictionary.bos():  
                continue
            if token_id == self.spec_decoder_dictionary.eos():  
                break
            decoded_tokens.append(self.spec_decoder_dictionary[token_id]) 
        
        return decoded_tokens

    @classmethod
    def build_model(cls, args, task):
        """Build a new model instance."""
        configuration = getattr(args, "configuration", None)
        if configuration is None:
            if args.arch not in ARCH_CONFIG_REGISTRY:
                raise ValueError(
                    f"Unknown arch '{args.arch}'. "
                    f"Available: {list(ARCH_CONFIG_REGISTRY.keys())}"
                )
            ARCH_CONFIG_REGISTRY[args.arch](args) 
        return cls(args, task.mol_encoder_dictionary, task.spec_decoder_dictionary)

@register_model_architecture("mol_trans_spec", "mol_trans_spec_bart_base")
def bart_base_architecture(args):
    args.configuration = BartConfig().from_pretrained('facebook/bart-base')


@register_model_architecture("mol_trans_spec", "mol_trans_spec_bart_large")
def bart_large_architecture(args):
    args.configuration = BartConfig().from_pretrained('facebook/bart-large')

@register_model_architecture("mol_trans_spec", "mol_trans_spec_t5_base")
def t5_base_architecture(args):
    args.configuration = T5Config.from_pretrained('t5-base')


@register_model_architecture("mol_trans_spec", "mol_trans_spec_t5_large")
def t5_large_architecture(args):
    args.configuration = T5Config.from_pretrained('t5-large')
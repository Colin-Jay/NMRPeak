import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
from unicore import utils
from unicore.models import ARCH_CONFIG_REGISTRY

from unicore.models import BaseUnicoreModel, register_model, register_model_architecture
from unicore.data import Dictionary
from .unimol import UniMolModel
from unicore.modules import LayerNorm
from typing import Optional, Dict, Any, List
from .unimol import base_architecture
from unicore.modules import init_bert_params

from transformers import BartConfig, BartModel, BartForConditionalGeneration, BartPreTrainedModel
from transformers import T5Config, T5ForConditionalGeneration

from nmrpeak.utils.beam_hypotheses import BeamHypotheses

logger = logging.getLogger(__name__)



@register_model("spec_trans_mol")
class SpecTransMolModel(BaseUnicoreModel):
    @staticmethod
    def add_args(parser):
        """Add model-specific arguments to the parser."""
        parser.add_argument(
            "--distance-loss",
            type=float,
            default=1.0,
            help="weight for the distance loss",
        )

    def __init__(self, args, spec_encoder_dictionary, mol_decoder_dictionary):
        super().__init__()
        # unimol_confG_architecture(args)
        self.args = args
        self.spec_encoder_dictionary = spec_encoder_dictionary
        self.mol_decoder_dictionary = mol_decoder_dictionary

        args.configuration.vocab_size = len(mol_decoder_dictionary)
        args.configuration.max_position_embeddings = 256
        if "t5" in args.arch:
            model = T5ForConditionalGeneration(args.configuration)
            self.spec_encoder = model.encoder
            self.mol_decoder = model.decoder
            self.final_logits_bias = torch.zeros(1)
        elif "bart" in args.arch:
            model = BartForConditionalGeneration(args.configuration)
            self.spec_encoder = model.model.encoder
            self.mol_decoder = model.model.decoder
            self.final_logits_bias = model.final_logits_bias

        if not self.args.share_embedding:
            self.spec_encoder.embed_tokens = nn.Embedding(len(spec_encoder_dictionary),
                                                    args.configuration.d_model,
                                                    spec_encoder_dictionary.pad())
        self.lm_head = model.lm_head
        # self.apply(init_bert_params)

        # self.post_init()

    def forward(self, sample):
        """Forward pass for contrastive learning."""
        # Obtain molecule and spectrum embeddings
        # print("models spec", sample['spec']['src_tokens'].shape)
        # print("models mol_seq", mol_seq['src_tokens'].shape)
        padding_mask = sample['spec']['src_tokens'].ne(self.spec_encoder_dictionary.pad())
        # mol_seq_label = mol_seq['src_tokens'][:, 1:]
        spec_embeddings = self.spec_encoder(sample['spec']['src_tokens'], padding_mask)
        
        mol_seq_input = sample['mol_seq']['src_tokens'][:, :-1]

        decoder_attention_mask = mol_seq_input.ne(self.mol_decoder_dictionary.pad())

        # print(mol_seq_input.shape, decoder_attention_mask.shape, spec_embeddings[0].shape, padding_mask.shape)
        logits = self.mol_decoder(mol_seq_input, decoder_attention_mask, spec_embeddings[0], padding_mask, use_cache=False)
        lm_logits = self.lm_head(logits[0])
        lm_logits = lm_logits + self.final_logits_bias.to(lm_logits.device)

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
        src_tokens = sample.get('mol_seq', {}).get('src_tokens')
        if src_tokens is not None:
            targets = [self.decode_sequence(seq) for seq in src_tokens]
        else:
            targets = None
        device = next(self.parameters()).device
        padding_mask = sample['spec']['src_tokens'].ne(self.spec_encoder_dictionary.pad()).to(device)
        batch_size = sample['spec']['src_tokens'].size(0)

        # Encode the spectrum once
        spec_embeddings = self.spec_encoder(sample['spec']['src_tokens'], padding_mask)

        if not use_beam_search or beam_size == 1:
            # ----------------- Greedy Search -----------------
            pred_ids = torch.zeros(batch_size, 1, dtype=torch.long, device=device).fill_(self.mol_decoder_dictionary.bos()) # Start with BOS token
            
            for i in range(max_len - 1):
                decoder_attention_mask = pred_ids.ne(self.mol_decoder_dictionary.pad())
                
                pred_output = self.mol_decoder(
                    pred_ids,
                    decoder_attention_mask,
                    spec_embeddings[0],
                    padding_mask,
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
            
            # 1. 扩展 encoder 输出以支持并行 beam search
            spec_embeddings_expanded = [
                spec_embeddings[0].repeat_interleave(beam_size, dim=0)
            ]
            padding_mask_expanded = padding_mask.repeat_interleave(beam_size, dim=0)
            
            # 2. 初始化生成序列（所有 beam 从 BOS 开始）
            generated = torch.zeros(
                batch_size * beam_size, max_len, 
                dtype=torch.long, device=device
            ).fill_(self.mol_decoder_dictionary.pad())
            generated[:, 0] = self.mol_decoder_dictionary.bos()
            
            # 3. 初始化 beam hypotheses（用于存储完成的序列）
            generated_hyps = [
                BeamHypotheses(beam_size * 2, 1.0)
                for _ in range(batch_size)
            ]
            
            # 4. 初始化 beam 分数
            beam_scores = torch.zeros(batch_size, beam_size, device=device)
            beam_scores[:, 1:] = -1e9  # 只有第一个 beam 初始分数为 0
            
            # 5. 跟踪完成状态
            cur_len = 1
            done = [False] * batch_size
            
            # 6. 主循环：逐步生成
            while cur_len < max_len:
                # 6.1 准备 decoder 输入
                decoder_attention_mask = generated[:, :cur_len].ne(self.mol_decoder_dictionary.pad())
                
                # 6.2 Decoder 前向传播
                pred_output = self.mol_decoder(
                    generated[:, :cur_len],
                    decoder_attention_mask,
                    spec_embeddings_expanded[0],
                    padding_mask_expanded,
                    use_cache=False
                )
                pred_output = self.lm_head(pred_output[0]) + self.final_logits_bias.to(device)
                
                # 6.3 计算 log probabilities
                scores = F.log_softmax(pred_output[:, -1] / temperature, dim=-1)
                vocab_size = scores.size(-1)
                
                # 6.4 累加历史分数
                _scores = scores + beam_scores.view(batch_size * beam_size, 1)
                _scores = _scores.view(batch_size, beam_size * vocab_size)
                
                # 6.5 选出 top-2k 候选（2倍是为了应对 EOS）
                next_scores, next_words = torch.topk(
                    _scores, 2 * beam_size, dim=-1, largest=True, sorted=True
                )
                
                # 6.6 为每个样本选择下一步的 beam
                next_batch_beam = []
                
                for sent_id in range(batch_size):
                    # 检查是否已完成
                    done[sent_id] = done[sent_id] or generated_hyps[sent_id].is_done(
                        next_scores[sent_id].max().item(), cur_len
                    )
                    
                    if done[sent_id]:
                        # 用 padding 填充
                        next_batch_beam.extend(
                            [(0, self.mol_decoder_dictionary.pad(), 0)] * beam_size
                        )
                        continue
                    
                    # 为这个样本选择 beam
                    next_sent_beam = []
                    
                    for idx, value in zip(next_words[sent_id], next_scores[sent_id]):
                        # 解码索引
                        beam_id = idx // vocab_size
                        word_id = idx % vocab_size
                        
                        # 计算全局 beam 索引
                        effective_beam_id = sent_id * beam_size + beam_id
                        
                        # 判断是否结束
                        if word_id == self.mol_decoder_dictionary.eos() or cur_len + 1 == max_len:
                            # 序列完成，加入 hypotheses
                            generated_hyps[sent_id].add(
                                generated[effective_beam_id, :cur_len].clone(),
                                value.item()
                            )
                        else:
                            # 继续这个 beam
                            next_sent_beam.append((value, word_id, effective_beam_id))
                        
                        # 收集够 beam_size 个就停止
                        if len(next_sent_beam) == beam_size:
                            break
                    
                    # 处理特殊情况：所有候选都遇到 EOS
                    if len(next_sent_beam) == 0:
                        next_sent_beam = [
                            (0, self.mol_decoder_dictionary.pad(), 0)
                        ] * beam_size
                    
                    next_batch_beam.extend(next_sent_beam)
                
                # 6.7 更新 beam 状态
                beam_scores = torch.tensor(
                    [x[0] for x in next_batch_beam], 
                    dtype=torch.float, device=device
                ).view(batch_size, beam_size)
                
                beam_words = torch.tensor(
                    [x[1] for x in next_batch_beam], 
                    dtype=torch.long, device=device
                )
                
                beam_idx = torch.tensor(
                    [x[2] for x in next_batch_beam], 
                    dtype=torch.long, device=device
                )
                
                # 6.8 重排序和添加新 token
                generated = generated[beam_idx, :]
                generated[:, cur_len] = beam_words
                
                # 6.9 更新长度
                cur_len += 1
                
                # 6.10 检查是否全部完成
                if all(done):
                    break
            
            # 7. 后处理：选择最佳序列
            final_sequences = []
            final_scores = []
            
            for i, hypotheses in enumerate(generated_hyps):
                if len(hypotheses) == 0:
                    # 没有完成的序列，使用当前最好的 beam
                    best_beam_idx = torch.argmax(beam_scores[i])
                    effective_beam_id = i * beam_size + best_beam_idx
                    final_sequences.append([generated[effective_beam_id, :cur_len].clone()])
                    final_scores.append([beam_scores[i, best_beam_idx].item()])
                else:
                    # 按分数排序，选出 top-k
                    sorted_hyps = sorted(hypotheses.hyp, key=lambda x: x[0], reverse=True)
                    n_best = min(len(sorted_hyps), beam_size)
                    
                    seqs = [hyp[1] for hyp in sorted_hyps[:n_best]]
                    scores = [hyp[0] for hyp in sorted_hyps[:n_best]]
                    
                    final_sequences.append(seqs)
                    final_scores.append(scores)
            
            # 8. 解码序列
            decoded_sequences = [
                [self.decode_sequence(seq) for seq in seqs]
                for seqs in final_sequences
            ]
            
            return decoded_sequences, final_scores, targets

    def decode_sequence(self, sequence):

        decoded_tokens = []
        for token_id in sequence:
            if token_id == self.mol_decoder_dictionary.bos():  
                continue
            if token_id == self.mol_decoder_dictionary.eos():  
                break
            decoded_tokens.append(self.mol_decoder_dictionary[token_id]) 
        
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
        return cls(args, task.spec_encoder_dictionary, task.mol_decoder_dictionary)

@register_model_architecture("spec_trans_mol", "spec_trans_mol_bart_base")
def bart_base_architecture(args):
    args.configuration = BartConfig().from_pretrained('facebook/bart-base')


@register_model_architecture("spec_trans_mol", "spec_trans_mol_bart_large")
def bart_large_architecture(args):
    args.configuration = BartConfig().from_pretrained('facebook/bart-large')

@register_model_architecture("spec_trans_mol", "spec_trans_mol_t5_base")
def t5_base_architecture(args):
    args.configuration = T5Config.from_pretrained('t5-base')


@register_model_architecture("spec_trans_mol", "spec_trans_mol_t5_large")
def t5_large_architecture(args):
    args.configuration = T5Config.from_pretrained('t5-large')
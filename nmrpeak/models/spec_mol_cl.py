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

@register_model("spec_mol_cl")
class SpecMolCLModel(BaseUnicoreModel):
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

    def __init__(self, args, spec_encoder_dictionary, mol_encoder_dictionary):
        super().__init__()
        self.args = args
        self.spec_encoder_dictionary = spec_encoder_dictionary
        self.mol_encoder_dictionary = mol_encoder_dictionary

        args.configuration.vocab_size = len(spec_encoder_dictionary)
        args.configuration.max_position_embeddings = 256
        if "t5" in args.arch:
            model = T5ForConditionalGeneration(args.configuration)
            self.spec_encoder = model.encoder
            # self.mol_decoder = model.decoder
            # self.final_logits_bias = torch.zeros(1)
        elif "bart" in args.arch:
            model = BartForConditionalGeneration(args.configuration)
            self.spec_encoder = model.model.encoder
            # self.mol_decoder = model.model.decoder
            # self.final_logits_bias = model.final_logits_bias

        self.mol_encoder = MolEncoder(mol_encoder_dictionary, args.configuration.d_model, args.unimol_pretrained_path, args.freeze_unimol)

        # if not self.args.share_embedding:
        #     self.spec_encoder.embed_tokens = nn.Embedding(len(encoder_dictionary),
        #                                             args.configuration.d_model,
        #                                             encoder_dictionary.pad())
        # self.lm_head = model.lm_head
        # self.apply(init_bert_params)

        # self.post_init()

    def forward(self, sample):
        """Forward pass for contrastive learning."""
        # Obtain molecule and spectrum embeddings
        # print("models spec", sample['spec']['src_tokens'].shape)
        # print("models sample", sample)

        padding_mask = sample['spec']['src_tokens'].ne(self.spec_encoder_dictionary.pad())
        spec_embeddings = self.spec_encoder(sample['spec']['src_tokens'], padding_mask)
        spec_embeddings = F.normalize(spec_embeddings[0][:, 0, :], dim=-1)

        # padding_mask = sample['mol_conf']['src_tokens'].ne(self.mol_encoder_dictionary.pad())
        # mol_seq_label = mol_seq['src_tokens'][:, 1:]
        mol_embeddings = self.mol_encoder(sample['mol_conf'])
        mol_embeddings = F.normalize(mol_embeddings[:, 0, :], dim=-1)

        # print("models mol_embeddings", mol_embeddings.shape)

        return mol_embeddings, spec_embeddings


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
        return cls(args, task.spec_encoder_dictionary, task.mol_encoder_dictionary)

@register_model_architecture("spec_mol_cl", "spec_mol_cl_bart_base")
def bart_base_architecture(args):
    args.configuration = BartConfig().from_pretrained('facebook/bart-base')


@register_model_architecture("spec_mol_cl", "spec_mol_cl_bart_large")
def bart_large_architecture(args):
    args.configuration = BartConfig().from_pretrained('facebook/bart-large')

@register_model_architecture("spec_mol_cl", "spec_mol_cl_t5_base")
def t5_base_architecture(args):
    args.configuration = T5Config.from_pretrained('t5-base')


@register_model_architecture("spec_mol_cl", "spec_mol_cl_t5_large")
def t5_large_architecture(args):
    args.configuration = T5Config.from_pretrained('t5-large')
# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


import logging
import os

import numpy as np
from unicore.data import (
    Dictionary,
    NestedDictionaryDataset,
    LMDBDataset,
    AppendTokenDataset,
    PrependTokenDataset,
    RightPadDataset,
    SortDataset,
    TokenizeDataset,
    RightPadDataset2D,
    RawLabelDataset,
    RawArrayDataset,
    FromNumpyDataset,
)
from nmrpeak.data import (
    KeyDataset,
    # BpeTokenDataset,
    RandomSmilesDataset,
    ConformerSampleDataset,
    DistanceDataset,
    EdgeTypeDataset,
    RemoveHydrogenDataset,
    AtomTypeDataset,
    NormalizeDataset,
    CroppingDataset,
    RightPadDatasetCoord,
    data_utils,
    NmrDataset,
    ParseFormulaDataset,
    NmrTypeDataset,
    NormNmrDataset, 
    TokenizedNmrDataset,
    NormNmrTypeDataset,
    NMRTokenizeDataset,
    FormulaDataset,
    SmilesTokenDataset,
)
from nmrpeak.data.tta_dataset import TTADataset
from unicore.tasks import UnicoreTask, register_task

# import sentencepiece as spm


logger = logging.getLogger(__name__)

@register_task("spec_mol_cl")
class SpecMolCLTask(UnicoreTask):

    @staticmethod
    def add_args(parser):
        """Add task-specific arguments to the parser."""
        parser.add_argument("data", help="downstream data path")
        parser.add_argument("--dict-path", type=str, help="dictionary path")
        parser.add_argument("--task-name", type=str, help="downstream task name")
        parser.add_argument("--no-shuffle", action="store_true", help="shuffle data")
        parser.add_argument(
            "--dict-name",
            default="dict.txt",
            help="dictionary file",
        )
        parser.add_argument(
            "--share-embedding",
            action="store_true",
            help="share encoder and decoder embedding",
        )
        parser.add_argument(
            "--shift-length",
            type=int,
            default=2795,
            help="shift decoder token number when shared embedding",
        )
        parser.add_argument(
            "--max-seq-len", type=int, help="number of positional embeddings to learn"
        )
        parser.add_argument(
            "--max-atoms",
            type=int,
            metavar="N",
            help="maximum number of atoms per molecule",
            default=512,
        )
        parser.add_argument(
            "--cl-temperature",
            type=float,
            default=0.1,
            help="Contrastive learning temperature",
        )
        parser.add_argument(
            "--cl-loss-mol-weight",
            type=float,
            default=0.5,
            help="Contrastive learning weight for mol to spec",
        )
        parser.add_argument("--use-cnmr", action="store_true", help="use CNMR data")
        parser.add_argument("--use-hnmr", action="store_true", help="use HNMR data")
        parser.add_argument("--use-h-nh", action="store_true", help="use H nH data")
        parser.add_argument("--use-h-jvalue", action="store_true", help="use H J-value data")
        parser.add_argument("--use-h-category", action="store_true", help="use H category data")
        parser.add_argument("--use-range-shift", action="store_true", 
                        help="use rangeMax/Min instead of centroid")
        parser.add_argument("--use-formula", action="store_true", help="use formula data")
        parser.add_argument("--use-spec-end-token", action="store_true", 
                        help="use spectrum end token")

    def __init__(self, args, spec_encoder_dictionary, mol_encoder_dictionary):
        super().__init__(args)
        self.spec_encoder_dictionary = spec_encoder_dictionary
        self.mol_encoder_dictionary = mol_encoder_dictionary
        self.seed = args.seed
        # self.share_embedding = args.share_embedding
        # self.shift_length = args.shift_length
        self.mask_idx = spec_encoder_dictionary.add_symbol("[MASK]", is_special=True)
        self.mask_idx = mol_encoder_dictionary.add_symbol("[MASK]", is_special=True)
        # if self.share_embedding:
        #     self.mask_idx = decoder_dictionary.add_symbol("[MASK]", is_special=True)

        self.use_cnmr = args.use_cnmr
        self.use_hnmr = args.use_hnmr
        self.use_h_nh = args.use_h_nh
        self.use_h_jvalue = args.use_h_jvalue
        self.use_h_category = args.use_h_category
        self.use_range_shift = args.use_range_shift
        self.use_formula = args.use_formula
        self.use_spec_end_token = args.use_spec_end_token
        
    @classmethod
    def setup_task(cls, args, **kwargs):
        
        spec_encoder_dictionary = Dictionary.load(os.path.join(args.dict_path, 'bart/total_dict.txt'))
        mol_encoder_dictionary = Dictionary.load(os.path.join(args.dict_path, 'uni-mol/mol_dict.txt'))

        logger.info("spec_encoder_dictionary: {} types".format(len(spec_encoder_dictionary)))
        logger.info("mol_encoder_dictionary: {} types".format(len(mol_encoder_dictionary)))

        return cls(args, spec_encoder_dictionary, mol_encoder_dictionary)

    def load_dataset(self, split, **kwargs):
        """Load a given dataset split.
        Args:
            split (str): name of the data scoure (e.g., train)
        """
        split_path = os.path.join(self.args.data,  split + ".lmdb")
        dataset = LMDBDataset(split_path)
        dataset = NormNmrDataset(dataset, use_cnmr=self.use_cnmr, use_hnmr=self.use_hnmr)

        def PrependAndAppend(dataset, pre_token, app_token):
            dataset = PrependTokenDataset(dataset, pre_token)
            return AppendTokenDataset(dataset, app_token)

        dataset = CroppingDataset(
            dataset, self.seed, "atoms", "coordinates", self.args.max_atoms
        )
        dataset = NormalizeDataset(dataset, "coordinates", normalize_coord=True)
        src_dataset = KeyDataset(dataset, "atoms")
        src_dataset = TokenizeDataset(
            src_dataset, self.mol_encoder_dictionary, max_seq_len=self.args.max_seq_len
        )
        coord_dataset = KeyDataset(dataset, "coordinates")

        src_dataset = PrependAndAppend(
            src_dataset, self.mol_encoder_dictionary.bos(), self.mol_encoder_dictionary.eos()
        )
        edge_type = EdgeTypeDataset(src_dataset, len(self.mol_encoder_dictionary))
        coord_dataset = FromNumpyDataset(coord_dataset)
        coord_dataset = PrependAndAppend(coord_dataset, 0.0, 0.0)
        distance_dataset = DistanceDataset(coord_dataset)

        # smiles_name = "smiles_canonical" 
        # mol_seq_dataset = KeyDataset(dataset, smiles_name)
        # mol_seq_dataset = RandomSmilesDataset(mol_seq_dataset, self.seed, prob=0)
        # if self.share_embedding: 
        #     mol_seq_dataset = SmilesTokenDataset(mol_seq_dataset, shift_length =self.shift_length)
        # else: 
        #     mol_seq_dataset = SmilesTokenDataset(mol_seq_dataset) 
        # mol_seq_dataset = PrependAndAppend(
        #     mol_seq_dataset, self.decoder_dictionary.bos(), self.decoder_dictionary.eos()
        # )

        spec_dataset = NMRTokenizeDataset(
            dataset,
            use_cnmr=self.use_cnmr,
            use_hnmr=self.use_hnmr,
            use_h_nh=self.use_h_nh,
            use_h_jvalue=self.use_h_jvalue,
            use_h_category=self.use_h_category,
            use_range_shift=self.use_range_shift,
            use_formula=self.use_formula,
            use_augmentation=True, 
            aug_peak_duplicate=True, 
            aug_peak_remove=True, 
            aug_single_shift=True, 
            aug_global_shift=True, 
            aug_hnmr_nh=True, 
            aug_hnmr_category=True, 
            aug_token_mask=True,
            aug_prob=1.0
        )
        
        original_spec_token_dataset = KeyDataset(spec_dataset, 'original_spec_token')
        # original_spec_token_decoder_dataset = KeyDataset(spec_dataset, 'original_spec_token_decoder')
        # augmented_spec_tokens_dataset = KeyDataset(spec_dataset, 'augmented_spec_tokens')
        # masked_spec_tokens_dataset = KeyDataset(spec_dataset, 'masked_spec_tokens')

        original_spec_token_dataset = TokenizeDataset(
                original_spec_token_dataset,
                self.spec_encoder_dictionary,
                max_seq_len=self.args.max_seq_len
        )

        original_spec_token_dataset = PrependAndAppend(
            original_spec_token_dataset, self.spec_encoder_dictionary.bos(), self.spec_encoder_dictionary.eos()
        )

        # augmented_spec_tokens_dataset = TokenizeDataset(
        #         augmented_spec_tokens_dataset,
        #         self.spec_encoder_dictionary,
        #         max_seq_len=self.args.max_seq_len
        # )

        # augmented_spec_tokens_dataset = PrependAndAppend(
        #     augmented_spec_tokens_dataset, self.spec_encoder_dictionary.bos(), self.spec_encoder_dictionary.eos()
        # )

        nest_dataset = NestedDictionaryDataset(
            {
                "mol_conf": {
                    "src_tokens": RightPadDataset(
                        src_dataset,
                        pad_idx=self.mol_encoder_dictionary.pad(),
                    ),
                    "src_coord": RightPadDatasetCoord(
                        coord_dataset,
                        pad_idx=self.mol_encoder_dictionary.pad(),
                    ),
                    "src_distance": RightPadDataset2D(
                        distance_dataset,
                        pad_idx=self.mol_encoder_dictionary.pad(),
                    ),
                    "src_edge_type": RightPadDataset2D(
                        edge_type,
                        pad_idx=self.mol_encoder_dictionary.pad(),
                    ),
                },
                "spec": {
                    "src_tokens": RightPadDataset(
                        original_spec_token_dataset,
                        pad_idx=self.spec_encoder_dictionary.pad(),
                    ),
                },
            },    
        )
        if not self.args.no_shuffle and split == "train":
            with data_utils.numpy_seed(self.args.seed):
                shuffle = np.random.permutation(len(nest_dataset))

            self.datasets[split] = SortDataset(
                nest_dataset,
                sort_order=[shuffle],
            )
        else:
            self.datasets[split] = nest_dataset

    def build_model(self, args):
        from unicore import models
        model = models.build_model(args, self)
        return model

    

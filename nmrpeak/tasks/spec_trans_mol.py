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
    FormulaDataset,
    SmilesTokenDataset,
)
from nmrpeak.data.tta_dataset import TTADataset
from unicore.tasks import UnicoreTask, register_task

# import sentencepiece as spm


logger = logging.getLogger(__name__)

@register_task("spec_trans_mol")
class SpecTransMolTask(UnicoreTask):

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
            help="shift decoder token number when shared embedding (shift_length=len(condition_dict))",
        )
        parser.add_argument(
            "--max-seq-len", type=int, help="number of positional embeddings to learn"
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
        
    def __init__(self, args, spec_encoder_dictionary, mol_decoder_dictionary):
        super().__init__(args)
        self.spec_encoder_dictionary = spec_encoder_dictionary
        self.mol_decoder_dictionary = mol_decoder_dictionary
        self.seed = args.seed
        self.share_embedding = args.share_embedding
        self.shift_length = args.shift_length
        self.mask_idx = spec_encoder_dictionary.add_symbol("[MASK]", is_special=True)
        if self.share_embedding:
            self.mask_idx = mol_decoder_dictionary.add_symbol("[MASK]", is_special=True)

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
        
        if args.share_embedding:
            # dictionary = Dictionary.load(os.path.join(args.data, args.dict_name))
            spec_encoder_dictionary = Dictionary.load(os.path.join(args.dict_path, 'bart/total_dict.txt'))
            mol_decoder_dictionary = Dictionary.load(os.path.join(args.dict_path, 'bart/total_dict.txt'))
        else:
            spec_encoder_dictionary = Dictionary.load(os.path.join(args.dict_path, 'bart/condition_dict.txt'))
            mol_decoder_dictionary = Dictionary.load(os.path.join(args.dict_path, 'bart/smiles_dict.txt'))


        logger.info("spec_encoder_dictionary: {} types".format(len(spec_encoder_dictionary)))
        logger.info("mol_decoder_dictionary: {} types".format(len(mol_decoder_dictionary)))

        return cls(args, spec_encoder_dictionary, mol_decoder_dictionary)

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

        smiles_name = "smiles_canonical" 
        mol_seq_dataset = KeyDataset(dataset, smiles_name)
        mol_seq_dataset = RandomSmilesDataset(mol_seq_dataset, self.seed, prob=0)
        if self.share_embedding: 
            mol_seq_dataset = SmilesTokenDataset(mol_seq_dataset, shift_length =self.shift_length)
        else: 
            mol_seq_dataset = SmilesTokenDataset(mol_seq_dataset) 
        mol_seq_dataset = PrependAndAppend(
            mol_seq_dataset, self.mol_decoder_dictionary.bos(), self.mol_decoder_dictionary.eos()
        )

        spec_dataset = TokenizedNmrDataset(
            dataset,
            use_cnmr=self.use_cnmr,
            use_hnmr=self.use_hnmr,
            use_h_nh=self.use_h_nh,
            use_h_jvalue=self.use_h_jvalue,
            use_h_category=self.use_h_category,
            use_range_shift=self.use_range_shift,
            use_formula=self.use_formula,
            use_spec_end_token=self.use_spec_end_token,
        )
        spec_dataset = TokenizeDataset(
                spec_dataset,
                self.spec_encoder_dictionary,
                max_seq_len=self.args.max_seq_len
        )

        spec_dataset = PrependAndAppend(
            spec_dataset, self.spec_encoder_dictionary.bos(), self.spec_encoder_dictionary.eos()
        )

        nest_dataset = NestedDictionaryDataset(
            {
                "spec": {
                    "src_tokens": RightPadDataset(
                        spec_dataset,
                        pad_idx=self.spec_encoder_dictionary.pad(),
                    ),
                },
                "mol_seq": {
                    "src_tokens": RightPadDataset(
                        mol_seq_dataset,
                        pad_idx=self.mol_decoder_dictionary.pad(),
                    ),
                }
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

    

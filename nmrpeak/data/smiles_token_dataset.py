import torch
from functools import lru_cache
from unicore.data import BaseWrapperDataset
import numpy as np
import logging
from transformers import AutoTokenizer
from smirk import SmirkTokenizerFast

logger = logging.getLogger(__name__)

class SmilesTokenDataset(BaseWrapperDataset):
    def __init__(self, dataset, max_seq_len: int = 512, shift_length: int = 0):
    # def __init__(self, dataset, tokenizer_name: str = "chandar-lab/NovoMolGen_32M_SMILES_BPE", 
    #              max_seq_len: int = 512, trust_remote_code: bool = True, shift_length: int = 0):
        self.dataset = dataset
        # self.tokenizer = AutoTokenizer.from_pretrained(
        #     tokenizer_name, 
        #     trust_remote_code=trust_remote_code
        # )
        self.tokenizer = SmirkTokenizerFast()
        
        self.max_seq_len = max_seq_len
        self.shift_length = shift_length

    def __len__(self):
        return len(self.dataset)

    def encode(self, smiles):

        # Tokenize the SMILES string
        # inputs = self.tokenizer(
        #     smiles, 
        #     return_tensors="pt", 
        #     padding=True,  # We'll handle padding at batch level
        #     truncation=True, 
        #     max_length=self.max_seq_len
        # )
        inputs = self.tokenizer(smiles)
        
        # Get token ids and convert to numpy
        x = torch.from_numpy(np.array(inputs['input_ids'])).squeeze().clone()
        # print(x)
        # Create a copy for mapping
        mapped_x = x.clone()
        
        # Apply the specific mappings
        idx0 = (x == 0)
        # idx1 = (x == 1)
        # idx2 = (x == 2)
        # idx3 = (x == 3)
        
        mapped_x[idx0] = 3      # 0 -> 3
        # mapped_x[idx1] = 1      # 1 -> 1 (no change)
        # mapped_x[idx2] = 0      # 2 -> 0
        # mapped_x[idx3] = 2      # 3 -> 2
        if self.shift_length > 0:
            mask = x > 0
            mapped_x[mask] = x[mask] + (self.shift_length) -1
        # print(mapped_x)
        return mapped_x
    
    @lru_cache(maxsize=16)
    def __getitem__(self, idx):
        smiles = self.dataset[idx]
        output = self.encode(smiles)
        
        return output
    
    

# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
from unicore import metrics
from unicore.losses import UnicoreLoss, register_loss

@register_loss("spec_trans_mol")
class SpecTransMolLoss(UnicoreLoss):
    def __init__(self, task):
        super().__init__(task)
        self.padding_idx = task.mol_decoder_dictionary.pad()

    def forward(self, model, sample):
        """Compute the loss for the given sample.

        Returns a tuple with three elements:
        1) the loss
        2) the sample size, which is used as the denominator for the gradient
        3) logging outputs to display while training
        """
        # print(sample['spec']['src_tokens'].shape)
        # print(sample['mol_seq']['src_tokens'].shape)

        net_output = model(sample)
        mol_seq_label = sample['mol_seq']['src_tokens'][:, 1:]  # Remove BOS token
        batch_size, _ = mol_seq_label.shape
        vocab_size = net_output.size(-1)
        
        # Create mask for non-padding tokens
        valid_mask = mol_seq_label.ne(self.padding_idx)  # [batch_size, seq_len-1]
        
        # Flatten and select valid tokens
        valid_indices = valid_mask.view(-1)  # [batch_size * （seq_len-1）]
        valid_logits = net_output.view(-1, vocab_size)[valid_indices]  # [num_valid, vocab_size]
        valid_targets = mol_seq_label.contiguous().view(-1)[valid_indices]  # [num_valid]
 
        loss = self.compute_loss(valid_logits, valid_targets)
        # Compute token-level accuracy
        with torch.no_grad():
            valid_preds = torch.argmax(valid_logits, dim=-1)
            token_hit = (valid_preds == valid_targets).sum().item()
            token_total = valid_targets.size(0)
            
            # Compute sentence-level accuracy
            sentence_hit = 0
            sentence_total = batch_size
            
            # Get predictions for the entire batch for sentence accuracy
            all_preds = torch.argmax(net_output, dim=-1)  # [batch_size, seq_len-1]
            
            for i in range(batch_size):
                sentence_mask = valid_mask[i]  # [seq_len-1]
                # Check if all valid positions are predicted correctly
                sentence_preds = all_preds[i][sentence_mask]
                sentence_targets = mol_seq_label[i][sentence_mask]
                if torch.equal(sentence_preds, sentence_targets):
                    sentence_hit += 1

        sample_size = sample["mol_seq"]["src_tokens"].size(0)
        logging_output = {
            "sample_size": 1,
            "bsz": sample['mol_seq']['src_tokens'].size(0),
            "seq_len": sample['spec']['src_tokens'].size(1) * sample['spec']['src_tokens'].size(0),
            "loss": loss.data,
            "token_hit": token_hit,
            "token_total": token_total,
            "sentence_hit": sentence_hit,
            "sentence_total": sentence_total,
        }

        return loss, sample_size, logging_output

    def compute_loss(self, valid_logits, valid_targets):
        # Compute cross entropy loss only on valid tokens
        loss = F.cross_entropy(valid_logits, valid_targets, reduction='mean')
        return loss

    @staticmethod
    def reduce_metrics(logging_outputs, split="valid") -> None:
        """Aggregate logging outputs from data parallel training."""

        # Basic metrics
        loss_sum = sum(log.get("loss", 0) for log in logging_outputs)
        sample_size = sum(log.get("sample_size", 0) for log in logging_outputs)
        bsz_sum = sum(log.get("bsz", 0) for log in logging_outputs)
        seq_len_sum = sum(log.get("seq_len", 0) for log in logging_outputs)
        
        # Token-level metrics
        token_hit_sum = sum(log.get("token_hit", 0) for log in logging_outputs)
        token_total_sum = sum(log.get("token_total", 1) for log in logging_outputs)
        
        # Sentence-level metrics
        sentence_hit_sum = sum(log.get("sentence_hit", 0) for log in logging_outputs)
        sentence_total_sum = sum(log.get("sentence_total", 1) for log in logging_outputs)
        
        metrics.log_scalar("loss", loss_sum / sample_size, bsz_sum, round=5)
        metrics.log_scalar("seq_len", seq_len_sum / bsz_sum, bsz_sum, round=3)

        token_accuracy = token_hit_sum / token_total_sum
        # print("token", token_accuracy, token_hit_sum, token_total_sum)
        metrics.log_scalar(
            "token_acc", 
            token_accuracy, 
            bsz_sum, 
            round=5
        )
        metrics.log_scalar("token_hit", token_hit_sum, bsz_sum, round=3)
        metrics.log_scalar("token_total", token_total_sum, bsz_sum, round=3)
    

        sentence_accuracy = sentence_hit_sum / sentence_total_sum
        # print("sent", sentence_accuracy, sentence_hit_sum, sentence_total_sum)

        metrics.log_scalar(
            "sentence_acc", 
            sentence_accuracy, 
            bsz_sum, 
            round=5
        )
        metrics.log_scalar("sentence_hit", sentence_hit_sum, bsz_sum, round=3)
        metrics.log_scalar("sentence_total", sentence_total_sum, bsz_sum, round=3)
    
    @staticmethod
    def logging_outputs_can_be_summed(is_train) -> bool:
        """
        Whether the logging outputs returned by `forward` can be summed
        across workers prior to calling `reduce_metrics`. Setting this
        to True will improves distributed training speed.
        """
        return is_train

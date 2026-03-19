# Copyright (c) DP Technology.
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import math
import torch
import torch.nn.functional as F
import pandas as pd
import numpy as np
from unicore import metrics
from unicore.losses import UnicoreLoss, register_loss


@register_loss("spec_mol_cl")
class SpecMolCLLoss(UnicoreLoss):

    def __init__(self, task):
        super().__init__(task)
        # print('task.args.activation_dropout', task.args.activation_dropout)
        self.cl_temperature  = task.args.cl_temperature

    def forward(self, model, sample):
        """Compute the loss for the given sample.

        Returns a tuple with three elements:
        1) the loss
        2) the sample size, which is used as the denominator for the gradient
        3) logging outputs to display while training
        """
        # print(sample['spec']['src_tokens'].shape)
        # print(sample['mol_seq']['src_tokens'].shape)
        net_output = model(
            sample,
        )
        # print(net_output.shape)
        # reg_output = net_output
        mol_embeddings, spec_embeddings = net_output
        # mol_embeddings = mol_embeddings[:,0,:]
        # spec_embeddings = spec_embeddings[:,0,:]
        loss_total, loss_cl, loss_mol, loss_spec = self.compute_loss(mol_embeddings, spec_embeddings)

        sample_size = sample["mol_conf"]["src_tokens"].size(0)
        # if not self.training:
        #     print('cl loss', self.training, loss, sample_size)
        
        if not self.training:
            logging_output = {
                "loss_total": loss_total.data,
                "loss_cl": loss_cl.data,
                "loss_mol": loss_mol.data,
                "loss_spec": loss_spec.data,
                "mol_embeddings": mol_embeddings.detach().cpu(),
                "spec_embeddings": spec_embeddings.detach().cpu(),
                "sample_size": 1,
                "bsz": sample_size,
            }
        else:
            logging_output = {
                "loss_total": loss_total.data,
                "loss_cl": loss_cl.data,
                "loss_mol": loss_mol.data,
                "loss_spec": loss_spec.data,
                "sample_size": 1,
                "bsz": sample_size,
            }
        return loss_cl, sample_size, logging_output

    def compute_loss(self, mol_embeddings, spec_embeddings):
        B = mol_embeddings.size(0)

        # triplet_loss = self.compute_triplet_loss(mol_embeddings, spec_embeddings, aug_spec_embeddings, margin=0.5)

        # mol_embeddings = torch.cat([mol_embeddings, mol_embeddings], dim=0)
        # spec_embeddings = torch.cat([spec_embeddings, aug_spec_embeddings], dim=0)

        # print(" mol_embeddings.shape, spec_embeddings.shape", mol_embeddings.shape, spec_embeddings.shape)
        logits = torch.mm(mol_embeddings, spec_embeddings.t()) / self.cl_temperature
        # print("logits", logits)
        labels = torch.arange(B, device=logits.device)

        loss_mol = F.cross_entropy(logits, labels, reduction='mean')      # mol -> spec
        loss_spec = F.cross_entropy(logits.t(), labels, reduction='mean') # spec -> mol
        # print("loss_mol", loss_mol)
        # print("loss_spec", loss_spec)
        loss_cl = (loss_mol + loss_spec)/2
        loss_total = loss_cl 
        return loss_total, loss_cl, loss_mol, loss_spec

    @staticmethod
    def reduce_metrics(logging_outputs, split="valid") -> None:
        """Aggregate logging outputs from data parallel training."""
        loss_total_sum = sum(log.get("loss_total", 0).float() for log in logging_outputs)
        loss_cl_sum = sum(log.get("loss_cl", 0).float() for log in logging_outputs)
        loss_mol_sum = sum(log.get("loss_mol", 0).float() for log in logging_outputs)
        loss_spec_sum = sum(log.get("loss_spec", 0).float() for log in logging_outputs)

        sample_size = sum(log.get("sample_size", 0) for log in logging_outputs)

        metrics.log_scalar("loss", loss_total_sum / sample_size, sample_size, round=5)
        metrics.log_scalar("loss_cl", loss_cl_sum / sample_size, sample_size, round=5)
        metrics.log_scalar("loss_mol", loss_mol_sum / sample_size, sample_size, round=5)
        metrics.log_scalar("loss_spec", loss_spec_sum / sample_size, sample_size, round=5)


        if "valid" in split or "test" in split:
            mol_embs = torch.cat([log["mol_embeddings"] for log in logging_outputs], dim=0)
            spec_embs = torch.cat([log["spec_embeddings"] for log in logging_outputs], dim=0)

            sims = (mol_embs @ spec_embs.T).cpu()  # [N, N]
            labels = torch.arange(sims.size(0), device=sims.device).view(-1, 1)

            # # mol->spec
            # _, topk_idx = sims.topk(10, dim=1)  # 每行取前10
            topk_idx = torch.argsort(sims, dim=1, descending=True)

            correct = (topk_idx == labels).nonzero(as_tuple=False)[:, 1] + 1  # [N,10] True/False
            # print(topk_idx.shape)
            # print(topk_idx[:10,:10])
            # print(labels[:, None].shape, labels[:, None][:10])
            # print(correct.shape, correct[:10, :10])
            top1 = (correct <= 1).float().mean().item()
            top5 = (correct <= 5).float().mean().item()
            top10 = (correct <= 10).float().mean().item()

            metrics.log_scalar(f"{split}_mol2spec_top1", top1, sample_size, round=3)
            metrics.log_scalar(f"{split}_mol2spec_top5", top5, sample_size, round=3)
            metrics.log_scalar(f"{split}_mol2spec_top10", top10, sample_size, round=3)

            # # spec->mol (转置)
            # _, topk_idx = sims.topk(10, dim=0)  # 每列取前10
            topk_idx = torch.argsort(sims, dim=0, descending=True)

            correct = (topk_idx == labels.view(1, -1)).nonzero(as_tuple=False)[:, 0] + 1  # [N,10] True/False
            top1 = (correct <= 1).float().mean().item()
            top5 = (correct <= 5).float().mean().item()
            top10 = (correct <= 10).float().mean().item()

            metrics.log_scalar(f"{split}_spec2mol_top1", top1, sample_size, round=3)
            metrics.log_scalar(f"{split}_spec2mol_top5", top5, sample_size, round=3)
            metrics.log_scalar(f"{split}_spec2mol_top10", top10, sample_size, round=3)
        

    @staticmethod
    def logging_outputs_can_be_summed(is_train) -> bool:
        """
        Whether the logging outputs returned by `forward` can be summed
        across workers prior to calling `reduce_metrics`. Setting this
        to True will improves distributed training speed.
        """
        return is_train

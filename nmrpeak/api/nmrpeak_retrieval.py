from nmrpeak.utils.process_mol import smi2mol, mol2conf, get_molecules_conf
from nmrpeak.utils.sort_similarities import batch_sort
from nmrpeak.data import ListDataset, get_molecules_conf_dataset, get_spec_dataset

import torch
import argparse
from nmrpeak.tasks.spec_mol_cl import SpecMolCLTask
from unicore import checkpoint_utils, distributed_utils, options, utils
import torch.nn.functional as F
from unicore.data import Dictionary
from pathlib import Path

def nmrpeak_retrieval_get_mol_conf_embedding(mol_conf=None, args=None, task=None, model=None):
    # Load the molecule encoder dictionary
    mol_encoder_dictionary = Dictionary.load(os.path.join(args.dict_path, 'uni-mol/mol_dict.txt'))
    mask_idx = mol_encoder_dictionary.add_symbol("[MASK]", is_special=True)

    # Create the dataset from molecule configuration
    mol_conf_dataset = ListDataset(mol_conf)

    mol_conf_dataset = get_molecules_conf_dataset(mol_conf_dataset, args, mol_encoder_dictionary)
    
    # Distributed setup
    use_fp16 = args.fp16
    use_cuda = torch.cuda.is_available() and not args.cpu
    if use_cuda:
        torch.cuda.set_device(args.device_id)

    # Set the distributed world size and rank
    if args.distributed_world_size > 1:
        data_parallel_world_size = distributed_utils.get_data_parallel_world_size()
        data_parallel_rank = distributed_utils.get_data_parallel_rank()
    else:
        data_parallel_world_size = 1
        data_parallel_rank = 0
    
    # Get the data iterator
    itr = task.get_batch_iterator(
        dataset=mol_conf_dataset,
        batch_size=args.batch_size,
        ignore_invalid_inputs=True,
        required_batch_size_multiple=args.required_batch_size_multiple,
        seed=args.seed,
        num_shards=data_parallel_world_size,
        shard_id=data_parallel_rank,
        num_workers=args.num_workers,
        data_buffer_size=args.data_buffer_size,
    ).next_epoch_itr(shuffle=False)

    mol_embs = []

    for i, sample in enumerate(itr):
        print(f'Processing molecule batch {i+1} / {len(itr)}')
        sample = utils.move_to_cuda(sample) if use_cuda else sample
        if len(sample) == 0:
            print('Empty sample, skipping...')
            continue
        mol_embeddings = model.mol_encoder(sample['mol_conf'])
        mol_embeddings = F.normalize(mol_embeddings[:, 0, :], dim=-1)
        mol_embs.append(mol_embeddings.detach().cpu())
        print(f'Finished batch nmrpeak_retrieval_get_mol_conf_embedding {i+1} / {len(itr)}', end='\r')
    mol_embs = torch.cat(mol_embs, dim=0)
    return mol_embs


def nmrpeak_retrieval_get_spec_embedding(spec_list=None, args=None, task=None, model=None):
    spec_encoder_dictionary = Dictionary.load(os.path.join(args.dict_path, 'bart/total_dict.txt'))
    mask_idx = spec_encoder_dictionary.add_symbol("[MASK]", is_special=True)

    # Create the dataset from molecule configuration
    spec_dataset = ListDataset(spec_list)

    spec_dataset = get_spec_dataset(spec_dataset, args, spec_encoder_dictionary)
    
    # Distributed setup
    use_fp16 = args.fp16
    use_cuda = torch.cuda.is_available() and not args.cpu
    if use_cuda:
        torch.cuda.set_device(args.device_id)

    # Set the distributed world size and rank
    if args.distributed_world_size > 1:
        data_parallel_world_size = distributed_utils.get_data_parallel_world_size()
        data_parallel_rank = distributed_utils.get_data_parallel_rank()
    else:
        data_parallel_world_size = 1
        data_parallel_rank = 0
    
    # Get the data iterator
    itr = task.get_batch_iterator(
        dataset=spec_dataset,
        batch_size=args.batch_size,
        ignore_invalid_inputs=True,
        required_batch_size_multiple=args.required_batch_size_multiple,
        seed=args.seed,
        num_shards=data_parallel_world_size,
        shard_id=data_parallel_rank,
        num_workers=args.num_workers,
        data_buffer_size=args.data_buffer_size,
    ).next_epoch_itr(shuffle=False)

    spec_embs = []
    for i, sample in enumerate(itr):
        print(f'Processing spec batch {i+1} / {len(itr)}')
        sample = utils.move_to_cuda(sample) if use_cuda else sample
        if len(sample) == 0:
            continue
        padding_mask = sample['spec']['src_tokens'].ne(spec_encoder_dictionary.pad())
        spec_embeddings = model.spec_encoder(sample['spec']['src_tokens'], padding_mask)
        spec_embeddings = F.normalize(spec_embeddings[0][:, 0, :], dim=-1)
        spec_embs.append(spec_embeddings.detach().cpu())
        print(f'Finished batch nmrpeak_retrieval_get_spec_embedding {i+1} / {len(itr)}', end='\r')
    spec_embs = torch.cat(spec_embs, dim=0)

    return spec_embs

def get_retrieval_task(retrieval_weight_path, namespace_obj):

    # Set up the arguments from the provided namespace
    args = argparse.Namespace(**namespace_obj.__dict__)
    args.distributed_world_size = 1
    
    # Set up the task and model
    nmrtask = SpecMolCLTask.setup_task(args)

    pretrain = torch.load(retrieval_weight_path, weights_only = False)
    model_states = pretrain['model']
        
    model = nmrtask.build_model(args)
    model.load_state_dict(model_states, strict=True)
    
    return args, nmrtask, model


def get_retrieval_config(dict_path, batch_size=64, nmr_type=None, base_dir=None, retrieval_weight_dir=None):
    retrieval_weight_path_H = '/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/spec_mol_cl/si_0820/c0_h1_nh1_j1_t1_r1_f0/lr3e-4_bs512_gpu1_t0.1_unimol_pretrain1_frozen0_spec_mol_cl_bart_base_spec_mol_cl_15000_250000/checkpoint_best.pt'
    retrieval_namespace_obj_H = argparse.Namespace(no_progress_bar=False, log_interval=1000, log_format='simple', tensorboard_logdir='/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/spec_mol_cl/si_0820/c0_h1_nh1_j1_t1_r1_f0/lr3e-4_bs512_gpu1_t0.1_unimol_pretrain1_frozen0_spec_mol_cl_bart_base_spec_mol_cl_15000_250000/tsb', wandb_project='', wandb_name='', seed=1, cpu=False, fp16=True, bf16=False, bf16_sr=False, allreduce_fp32_grad=False, fp16_no_flatten_grads=False, fp16_init_scale=4, fp16_scale_window=256, fp16_scale_tolerance=0.0, min_loss_scale=0.0001, threshold_loss_scale=None, user_dir='./unimol', empty_cache_freq=0, all_gather_list_size=16384, suppress_crashes=False, profile=False, ema_decay=-1.0, validate_with_ema=False, loss='spec_mol_cl', optimizer='adam', lr_scheduler='polynomial_decay', task='spec_mol_cl', num_workers=8, skip_invalid_size_inputs_valid_test=False, batch_size=512, required_batch_size_multiple=1, data_buffer_size=10, train_subset='train', valid_subset='valid', validate_interval=1, validate_interval_updates=50000, validate_after_updates=0, fixed_validation_seed=None, disable_validation=False, batch_size_valid=512, max_valid_steps=None, curriculum=0, distributed_world_size=1, distributed_rank=0, distributed_backend='nccl', distributed_init_method='env://', distributed_port=-1, device_id=0, distributed_no_spawn=True, ddp_backend='c10d', bucket_cap_mb=25, fix_batches_to_gpus=False, find_unused_parameters=False, fast_stat_sync=False, broadcast_buffers=False, nprocs_per_node=1, arch='spec_mol_cl_bart_base', max_epoch=0, max_update=250000, stop_time_hours=0, clip_norm=1.0, per_sample_clip_norm=0, update_freq=[1], lr=[0.0003], stop_min_lr=-1, save_dir='/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/spec_mol_cl/si_0820/c0_h1_nh1_j1_t1_r1_f0/lr3e-4_bs512_gpu1_t0.1_unimol_pretrain1_frozen0_spec_mol_cl_bart_base_spec_mol_cl_15000_250000', tmp_save_dir='./', restore_file='checkpoint_last.pt', finetune_from_model=None, load_from_ema=False, reset_dataloader=False, reset_lr_scheduler=False, reset_meters=False, reset_optimizer=False, optimizer_overrides='{}', save_interval=1, save_interval_updates=50000, keep_interval_updates=1, keep_last_epochs=1, keep_best_checkpoints=-1, no_save=False, no_epoch_checkpoints=True, no_last_checkpoints=False, no_save_optimizer_state=False, best_checkpoint_metric='loss', maximize_best_checkpoint_metric=False, patience=-1, checkpoint_suffix='', unimol_pretrained_path='/fs_mol/fjxu/Spectra/NMR/NMRNet_results/saved/mol_pre_all_h_220816.pt', freeze_unimol=False, data='/fs_mol/fjxu/proj_data/Spectra/NMR/si_0820/lmdb_dataset', task_name=None, no_shuffle=False, dict_name='dict.txt', share_embedding=False, shift_length=2795, max_seq_len=512, max_atoms=512, cl_temperature=0.1, cl_loss_mol_weight=0.5, use_cnmr=False, use_hnmr=True, use_h_nh=True, use_h_jvalue=True, use_h_category=True, use_range_shift=True, use_formula=False, use_spec_end_token=False, adam_betas='(0.9, 0.99)', adam_eps=1e-06, weight_decay=0.0, force_anneal=None, warmup_updates=15000, warmup_ratio=-1.0, end_learning_rate=0.0, power=1.0, total_num_update=250000, no_seed_provided=False)
    retrieval_namespace_obj_H.dict_path = dict_path
    retrieval_namespace_obj_H.batch_size = batch_size

    retrieval_weight_paths_C = '/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/spec_mol_cl/si_0820/c1_h0_nh0_j0_t0_r0_f0/lr3e-4_bs512_gpu1_t0.1_unimol_pretrain1_frozen0_spec_mol_cl_bart_base_spec_mol_cl_15000_250000/checkpoint_best.pt'
    retrieval_namespace_obj_C = argparse.Namespace(no_progress_bar=False, log_interval=1000, log_format='simple', tensorboard_logdir='/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/spec_mol_cl/si_0820/c1_h0_nh0_j0_t0_r0_f0/lr3e-4_bs512_gpu1_t0.1_unimol_pretrain1_frozen0_spec_mol_cl_bart_base_spec_mol_cl_15000_250000/tsb', wandb_project='', wandb_name='', seed=1, cpu=False, fp16=True, bf16=False, bf16_sr=False, allreduce_fp32_grad=False, fp16_no_flatten_grads=False, fp16_init_scale=4, fp16_scale_window=256, fp16_scale_tolerance=0.0, min_loss_scale=0.0001, threshold_loss_scale=None, user_dir='./unimol', empty_cache_freq=0, all_gather_list_size=16384, suppress_crashes=False, profile=False, ema_decay=-1.0, validate_with_ema=False, loss='spec_mol_cl', optimizer='adam', lr_scheduler='polynomial_decay', task='spec_mol_cl', num_workers=8, skip_invalid_size_inputs_valid_test=False, batch_size=512, required_batch_size_multiple=1, data_buffer_size=10, train_subset='train', valid_subset='valid', validate_interval=1, validate_interval_updates=50000, validate_after_updates=0, fixed_validation_seed=None, disable_validation=False, batch_size_valid=512, max_valid_steps=None, curriculum=0, distributed_world_size=1, distributed_rank=0, distributed_backend='nccl', distributed_init_method='env://', distributed_port=-1, device_id=0, distributed_no_spawn=True, ddp_backend='c10d', bucket_cap_mb=25, fix_batches_to_gpus=False, find_unused_parameters=False, fast_stat_sync=False, broadcast_buffers=False, nprocs_per_node=1, arch='spec_mol_cl_bart_base', max_epoch=0, max_update=250000, stop_time_hours=0, clip_norm=1.0, per_sample_clip_norm=0, update_freq=[1], lr=[0.0003], stop_min_lr=-1, save_dir='/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/spec_mol_cl/si_0820/c1_h0_nh0_j0_t0_r0_f0/lr3e-4_bs512_gpu1_t0.1_unimol_pretrain1_frozen0_spec_mol_cl_bart_base_spec_mol_cl_15000_250000', tmp_save_dir='./', restore_file='checkpoint_last.pt', finetune_from_model=None, load_from_ema=False, reset_dataloader=False, reset_lr_scheduler=False, reset_meters=False, reset_optimizer=False, optimizer_overrides='{}', save_interval=1, save_interval_updates=50000, keep_interval_updates=1, keep_last_epochs=1, keep_best_checkpoints=-1, no_save=False, no_epoch_checkpoints=True, no_last_checkpoints=False, no_save_optimizer_state=False, best_checkpoint_metric='loss', maximize_best_checkpoint_metric=False, patience=-1, checkpoint_suffix='', unimol_pretrained_path='/fs_mol/fjxu/Spectra/NMR/NMRNet_results/saved/mol_pre_all_h_220816.pt', freeze_unimol=False, data='/fs_mol/fjxu/proj_data/Spectra/NMR/si_0820/lmdb_dataset', task_name=None, no_shuffle=False, dict_name='dict.txt', share_embedding=False, shift_length=2795, max_seq_len=512, max_atoms=512, cl_temperature=0.1, cl_loss_mol_weight=0.5, use_cnmr=True, use_hnmr=False, use_h_nh=False, use_h_jvalue=False, use_h_category=False, use_range_shift=False, use_formula=False, use_spec_end_token=False, adam_betas='(0.9, 0.99)', adam_eps=1e-06, weight_decay=0.0, force_anneal=None, warmup_updates=15000, warmup_ratio=-1.0, end_learning_rate=0.0, power=1.0, total_num_update=250000, no_seed_provided=False)
    retrieval_namespace_obj_C.dict_path = dict_path
    retrieval_namespace_obj_C.batch_size = batch_size

    retrieval_weight_paths_CH = '/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/spec_mol_cl/si_0820/c1_h1_nh1_j1_t1_r1_f0/lr3e-4_bs512_gpu1_t0.1_unimol_pretrain1_frozen0_spec_mol_cl_bart_base_spec_mol_cl_15000_250000/checkpoint_best.pt'
    retrieval_namespace_obj_CH = argparse.Namespace(no_progress_bar=False, log_interval=1000, log_format='simple', tensorboard_logdir='/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/spec_mol_cl/si_0820/c1_h1_nh1_j1_t1_r1_f0/lr3e-4_bs512_gpu1_t0.1_unimol_pretrain1_frozen0_spec_mol_cl_bart_base_spec_mol_cl_15000_250000/tsb', wandb_project='', wandb_name='', seed=1, cpu=False, fp16=True, bf16=False, bf16_sr=False, allreduce_fp32_grad=False, fp16_no_flatten_grads=False, fp16_init_scale=4, fp16_scale_window=256, fp16_scale_tolerance=0.0, min_loss_scale=0.0001, threshold_loss_scale=None, user_dir='./unimol', empty_cache_freq=0, all_gather_list_size=16384, suppress_crashes=False, profile=False, ema_decay=-1.0, validate_with_ema=False, loss='spec_mol_cl', optimizer='adam', lr_scheduler='polynomial_decay', task='spec_mol_cl', num_workers=8, skip_invalid_size_inputs_valid_test=False, batch_size=512, required_batch_size_multiple=1, data_buffer_size=10, train_subset='train', valid_subset='valid', validate_interval=1, validate_interval_updates=50000, validate_after_updates=0, fixed_validation_seed=None, disable_validation=False, batch_size_valid=512, max_valid_steps=None, curriculum=0, distributed_world_size=1, distributed_rank=0, distributed_backend='nccl', distributed_init_method='env://', distributed_port=-1, device_id=0, distributed_no_spawn=True, ddp_backend='c10d', bucket_cap_mb=25, fix_batches_to_gpus=False, find_unused_parameters=False, fast_stat_sync=False, broadcast_buffers=False, nprocs_per_node=1, arch='spec_mol_cl_bart_base', max_epoch=0, max_update=250000, stop_time_hours=0, clip_norm=1.0, per_sample_clip_norm=0, update_freq=[1], lr=[0.0003], stop_min_lr=-1, save_dir='/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/spec_mol_cl/si_0820/c1_h1_nh1_j1_t1_r1_f0/lr3e-4_bs512_gpu1_t0.1_unimol_pretrain1_frozen0_spec_mol_cl_bart_base_spec_mol_cl_15000_250000', tmp_save_dir='./', restore_file='checkpoint_last.pt', finetune_from_model=None, load_from_ema=False, reset_dataloader=False, reset_lr_scheduler=False, reset_meters=False, reset_optimizer=False, optimizer_overrides='{}', save_interval=1, save_interval_updates=50000, keep_interval_updates=1, keep_last_epochs=1, keep_best_checkpoints=-1, no_save=False, no_epoch_checkpoints=True, no_last_checkpoints=False, no_save_optimizer_state=False, best_checkpoint_metric='loss', maximize_best_checkpoint_metric=False, patience=-1, checkpoint_suffix='', unimol_pretrained_path='/fs_mol/fjxu/Spectra/NMR/NMRNet_results/saved/mol_pre_all_h_220816.pt', freeze_unimol=False, data='/fs_mol/fjxu/proj_data/Spectra/NMR/si_0820/lmdb_dataset', task_name=None, no_shuffle=False, dict_name='dict.txt', share_embedding=False, shift_length=2795, max_seq_len=512, max_atoms=512, cl_temperature=0.1, cl_loss_mol_weight=0.5, use_cnmr=True, use_hnmr=True, use_h_nh=True, use_h_jvalue=True, use_h_category=True, use_range_shift=True, use_formula=False, use_spec_end_token=False, adam_betas='(0.9, 0.99)', adam_eps=1e-06, weight_decay=0.0, force_anneal=None, warmup_updates=15000, warmup_ratio=-1.0, end_learning_rate=0.0, power=1.0, total_num_update=250000, no_seed_provided=False)
    retrieval_namespace_obj_CH.dict_path = dict_path
    retrieval_namespace_obj_CH.batch_size = batch_size

    retrieval_config = {
        'H': {
            'retrieval_weight_path': retrieval_weight_path_H,
            'namespace_obj': retrieval_namespace_obj_H  
        },
        'C': {
            'retrieval_weight_path': retrieval_weight_paths_C,
            'namespace_obj': retrieval_namespace_obj_C  
        },
        'CH': {
            'retrieval_weight_path': retrieval_weight_paths_CH,
            'namespace_obj': retrieval_namespace_obj_CH  
        }
    }
    if nmr_type:
        retrieval_config = {nmr_type: retrieval_config[nmr_type]}

    for nmr_type in retrieval_config.keys():
        if retrieval_weight_dir:
            path_dir = Path(base_dir) / 'retrieval' / 'all_weights' / retrieval_weight_dir / nmr_type
            pt_paths = list(path_dir.glob('**/*.pt'))
            retrieval_config[nmr_type]['retrieval_weight_path'] = pt_paths[0]

        retrieval_weight_path = retrieval_config[nmr_type]['retrieval_weight_path']
        namespace_obj = retrieval_config[nmr_type]['namespace_obj']
        
        args, task, model = get_retrieval_task(retrieval_weight_path, namespace_obj)
        
        # Add args, task, and models to the prediction_config
        retrieval_config[nmr_type]['args'] = args
        retrieval_config[nmr_type]['task'] = task
        retrieval_config[nmr_type]['model'] = model
    
    return retrieval_config

import torch
import numpy as np
import faiss
from typing import List, Dict, Union, Tuple, Optional
from enum import Enum
from nmrpeak.utils.spectrum_similarity_scorer import CNMRSimilarityScorer, HNMRSimilarityScorer
from nmrpeak.utils.transform_token import convert_peaks_list, parse_molecular_formula_to_dict


class RetrievalType(Enum):
    """Retrieval task type enumeration"""
    M2M = "m2m"  # Molecule to Molecule
    M2S = "m2s"  # Molecule to Spectrum
    S2S = "s2s"  # Spectrum to Spectrum
    S2M = "s2m"  # Spectrum to Molecule


class MoleculeInput:
    """Container for molecule input data with priority handling"""
    def __init__(self, 
                 faiss_index=None,
                 embedding=None,
                 mol_conf_list=None,
                 smiles_list=None):
        self.faiss_index = faiss_index
        self.embedding = embedding
        self.mol_conf_list = mol_conf_list
        self.smiles_list = smiles_list
    
    def get_priority_type(self):
        """Get the highest priority available input type"""
        if self.faiss_index is not None:
            return 'faiss_index'
        elif self.embedding is not None:
            return 'embedding'
        elif self.mol_conf_list is not None:
            return 'mol_conf_list'
        elif self.smiles_list is not None:
            return 'smiles_list'
        else:
            return None
    
    def get_data(self, target_type):
        """Get data for the specified type"""
        if target_type == 'faiss_index':
            return self.faiss_index
        elif target_type == 'embedding':
            return self.embedding
        elif target_type == 'mol_conf_list':
            return self.mol_conf_list
        elif target_type == 'smiles_list':
            return self.smiles_list
        else:
            raise ValueError(f"Unknown target type: {target_type}")


class SpectrumInput:
    """Container for spectrum input data with priority handling"""
    def __init__(self,
                 faiss_index=None,
                 embedding=None,
                 spec_list=None):
        self.faiss_index = faiss_index
        self.embedding = embedding
        self.spec_list = spec_list
    
    def get_priority_type(self):
        """Get the highest priority available input type"""
        if self.faiss_index is not None:
            return 'faiss_index'
        elif self.embedding is not None:
            return 'embedding'
        elif self.spec_list is not None:
            return 'spec_list'
        else:
            return None
    
    def get_data(self, target_type):
        """Get data for the specified type"""
        if target_type == 'faiss_index':
            return self.faiss_index
        elif target_type == 'embedding':
            return self.embedding
        elif target_type == 'spec_list':
            return self.spec_list
        else:
            raise ValueError(f"Unknown target type: {target_type}")

# def batch_sort(similarities, top_k, batch_size=1000):

#     num_samples = similarities.shape[0]
#     all_indices = []
    
#     # for start_idx in range(0, num_samples, batch_size):
#     for start_idx in tqdm(range(0, num_samples, batch_size), desc="sorting batches", total=(num_samples // batch_size) + 1):
#         end_idx = min(start_idx + batch_size, num_samples)
#         batch_similarities = similarities[start_idx:end_idx]
#         batch_indices = np.argsort(-batch_similarities, axis=1)[:, :top_k]
#         all_indices.append(batch_indices)
    
#     return np.vstack(all_indices)

def rule_based_spec_similarity(spec1, spec2, nmr_type, c_scorer, h_scorer, spec_to_spec_rule_c_weight=0.5):
    """
    Calculate spectrum similarity based on rules
    
    Args:
        spec1: First spectrum data
        spec2: Second spectrum data
        nmr_type: NMR type ('C', 'H', 'CH')
        spec_to_spec_rule_c_weight: Weight for C spectrum in CH type
    
    Returns:
        float: Similarity score
    """
    
    if nmr_type == 'H':
        # Calculate only H spectrum similarity
        spec1_h = convert_peaks_list([peak for peak in spec1['h_nmr_peaks']])
        spec2_h = convert_peaks_list([peak for peak in spec2['h_nmr_peaks']])
        h_score = h_scorer.calculate_similarity_score(spec1_h, spec2_h)
        return h_score['similarity']
    
    elif nmr_type == 'C':
        # Calculate only C spectrum similarity
        spec1_c = [peak['delta (ppm)'] for peak in spec1['c_nmr_peaks']]
        spec2_c = [peak['delta (ppm)'] for peak in spec2['c_nmr_peaks']]
        c_score = c_scorer.calculate_similarity_score(spec1_c, spec2_c)
        return c_score['similarity']
    
    elif nmr_type == 'CH':
        # Calculate weighted similarity of H and C spectra
        spec1_h = convert_peaks_list([peak for peak in spec1['h_nmr_peaks']])
        spec2_h = convert_peaks_list([peak for peak in spec2['h_nmr_peaks']])
        h_score = h_scorer.calculate_similarity_score(spec1_h, spec2_h)
        h_similarity = h_score['similarity']
        
        spec1_c = [peak['delta (ppm)'] for peak in spec1['c_nmr_peaks']]
        spec2_c = [peak['delta (ppm)'] for peak in spec2['c_nmr_peaks']]
        c_score = c_scorer.calculate_similarity_score(spec1_c, spec2_c)
        c_similarity = c_score['similarity']
        
        # Calculate combined score using weights
        combined_score = (c_similarity * spec_to_spec_rule_c_weight + 
                         h_similarity * (1 - spec_to_spec_rule_c_weight))
        return combined_score
    
    else:
        raise ValueError(f"Unsupported NMR type: {nmr_type}. Supported types: 'C', 'H', 'CH'")

def compute_embedding_based_similarity(query_emb: np.ndarray, 
                                      db_emb: np.ndarray,
                                      chunk_size: int = 1000) -> np.ndarray:
    """
    Compute cosine similarity between query and database embeddings.
    
    Args:
        query_emb: Query embeddings, shape (N_query, dim)
        db_emb: Database embeddings, shape (N_db, dim)
        chunk_size: Batch size for database processing
    
    Returns:
        Similarity matrix, shape (N_query, N_db)
    """
    n_query = query_emb.shape[0]
    n_db = db_emb.shape[0]
    similarities = np.zeros((n_query, n_db), dtype=np.float32)
    
    # Process database in batches
    for i in range(0, n_db, chunk_size):
        end_idx = min(i + chunk_size, n_db)
        batch_db_emb = db_emb[i:end_idx]
        
        # Compute cosine similarity: query @ db.T
        batch_sim = np.dot(query_emb, batch_db_emb.T)
        similarities[:, i:end_idx] = batch_sim
    
    return similarities


# def compute_rule_based_similarity(query_specs: List,
#                                   db_specs: List,
#                                   batch_size: int = 1000,
#                                   nmr_type: str = 'H', 
#                                   spec_to_spec_rule_c_weight: float = 0.5) -> np.ndarray:

#     n_query = len(query_specs)
#     n_db = len(db_specs)
#     similarities = np.zeros((n_query, n_db), dtype=np.float32)
    
#     for i in range(n_query):
#         for j in range(0, n_db, batch_size):
#             end_idx = min(j + batch_size, n_db)
#             for k in range(j, end_idx):
#                 similarities[i, k] = rule_based_spec_similarity(
#                     query_specs[i], db_specs[k], nmr_type, spec_to_spec_rule_c_weight
#                 )
    
#     return similarities

import numpy as np
from multiprocessing import Pool, Array
from typing import List
import os
from tqdm import tqdm

def compute_rule_based_similarity(query_specs: List,
                                        db_specs: List,
                                        chunk_size: int = 1000,
                                        nmr_type: str = 'H', 
                                        c_scorer: CNMRSimilarityScorer = CNMRSimilarityScorer(), 
                                        h_scorer: HNMRSimilarityScorer = HNMRSimilarityScorer(),
                                        spec_to_spec_rule_c_weight: float = 0.5,
                                        use_multiprocess: bool = False,
                                        ) -> np.ndarray:
    """
    Compute similarity using shared memory to avoid data copying.
    """
    n_query = len(query_specs)
    n_db = len(db_specs)
    if use_multiprocess:
        args_list = [(i, chunk_size, nmr_type, c_scorer, h_scorer, spec_to_spec_rule_c_weight) 
                    for i in range(n_query)]
        
        with Pool(initializer=_init_worker,
                initargs=(query_specs, db_specs)) as pool:
            results_iter = pool.imap(_process_single_query_shared, args_list)
            # results = list(results_iter)
            results = list(tqdm(results_iter,
                                total=len(args_list),
                                desc='Retrieving rule-based similarities with multiprocessing'))
        similarities = np.vstack(results)
    else:
        similarities = np.zeros((n_query, n_db), dtype=np.float32)
        
        # for i in range(n_query):
        #     for j in range(0, n_db, chunk_size):
        #         end_idx = min(j + chunk_size, n_db)
        #         for k in range(j, end_idx):
        #             similarities[i, k] = rule_based_spec_similarity(
        #                 query_specs[i], db_specs[k], nmr_type, c_scorer, h_scorer, spec_to_spec_rule_c_weight
        #             )


        if n_query == 1 and n_db > 10000:

            query_spec = query_specs[0]

            with Pool(initializer=_init_worker_rule_based_spec_similarity, initargs=(query_spec, nmr_type, spec_to_spec_rule_c_weight)) as pool:
                for k, sim in enumerate(pool.imap(compute_single_rule_based_spec_similarity, db_specs)):
                    similarities[0, k] = sim

        else:
            for i in range(n_query):
                for j in range(0, n_db, chunk_size):
                    end_idx = min(j + chunk_size, n_db)
                    for k in range(j, end_idx):
                        similarities[i, k] = rule_based_spec_similarity(
                            query_specs[i], db_specs[k], nmr_type, c_scorer, h_scorer, spec_to_spec_rule_c_weight
                        )
    return similarities

def _init_worker(query_specs, db_specs):
    """初始化工作进程，设置全局数据"""
    global _global_query_specs, _global_db_specs
    _global_query_specs = query_specs
    _global_db_specs = db_specs

def _process_single_query_shared(args):
    """使用共享数据处理的单个查询"""
    i, chunk_size, nmr_type, c_scorer, h_scorer, spec_to_spec_rule_c_weight = args
    n_db = len(_global_db_specs)
    query_similarities = np.zeros(n_db, dtype=np.float32)
    
    for j in range(0, n_db, chunk_size):
        end_idx = min(j + chunk_size, n_db)
        for k in range(j, end_idx):
            query_similarities[k] = rule_based_spec_similarity(
                _global_query_specs[i], _global_db_specs[k], nmr_type, c_scorer, h_scorer, spec_to_spec_rule_c_weight
            )
    
    return query_similarities

def convert_mol_to_embedding(mol_input: MoleculeInput,
                            nmr_type: str,
                            retrieval_config: Dict) -> np.ndarray:
    """
    Convert molecule input to embeddings based on priority.
    
    Args:
        mol_input: MoleculeInput object
        nmr_type: NMR type ('H', 'C', 'CH')
        retrieval_config: Retrieval configuration dictionary
    
    Returns:
        Embeddings as numpy array, shape (N, dim)
    """
    priority_type = mol_input.get_priority_type()
    
    if priority_type is None:
        raise ValueError("MoleculeInput has no valid data")
    
    if priority_type == 'faiss_index':
        raise ValueError("FAISS index cannot be converted to embedding")
    
    if priority_type == 'embedding':
        emb = mol_input.embedding
        if isinstance(emb, torch.Tensor):
            return emb.cpu().numpy()
        return np.array(emb)
    
    # Need to compute embedding from raw data
    args = retrieval_config[nmr_type]['args']
    task = retrieval_config[nmr_type]['task']
    model = retrieval_config[nmr_type]['model']
    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    if priority_type == 'mol_conf_list':
        mol_conf = mol_input.mol_conf_list
    elif priority_type == 'smiles_list':
        # from your_module import get_molecules_conf
        mol_conf = get_molecules_conf(mol_input.smiles_list)
    else:
        raise ValueError(f"Unsupported molecule type: {priority_type}")
    
    # from your_module import nmrpeak_retrieval_get_mol_conf_embedding
    emb = nmrpeak_retrieval_get_mol_conf_embedding(
        mol_conf=mol_conf,
        args=args,
        task=task,
        model=model
    )
    model = model.cpu()
    return emb.cpu().numpy() if isinstance(emb, torch.Tensor) else np.array(emb)


def convert_spec_to_embedding(spec_input: SpectrumInput,
                             nmr_type: str,
                             retrieval_config: Dict) -> np.ndarray:
    """
    Convert spectrum input to embeddings based on priority.
    
    Args:
        spec_input: SpectrumInput object
        nmr_type: NMR type ('H', 'C', 'CH')
        retrieval_config: Retrieval configuration dictionary
    
    Returns:
        Embeddings as numpy array, shape (N, dim)
    """
    priority_type = spec_input.get_priority_type()
    
    if priority_type is None:
        raise ValueError("SpectrumInput has no valid data")
    
    if priority_type == 'faiss_index':
        raise ValueError("FAISS index cannot be converted to embedding")
    
    if priority_type == 'embedding':
        emb = spec_input.embedding
        if isinstance(emb, torch.Tensor):
            return emb.cpu().numpy()
        return np.array(emb)
    
    # Need to compute embedding from raw data
    if priority_type == 'spec_list':
        args = retrieval_config[nmr_type]['args']
        task = retrieval_config[nmr_type]['task']
        model = retrieval_config[nmr_type]['model']
        # Setup device
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = model.to(device)
        model.eval()
        # from your_module import nmrpeak_retrieval_get_spec_embedding
        emb = nmrpeak_retrieval_get_spec_embedding(
            spec_list=spec_input.spec_list,
            args=args,
            task=task,
            model=model
        )
        model = model.cpu()
        return emb.cpu().numpy() if isinstance(emb, torch.Tensor) else np.array(emb)
    
    raise ValueError(f"Unsupported spectrum type: {priority_type}")


def faiss_search(query_emb: np.ndarray,
                faiss_index,
                top_k: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Search using FAISS index.
    
    Args:
        query_emb: Query embeddings, shape (N_query, dim)
        faiss_index: FAISS index
        top_k: Number of top results to return
    
    Returns:
        Tuple of (scores, indices), both shape (N_query, top_k)
    """
    scores, indices = faiss_index.search(query_emb.astype('float32'), top_k)
    return scores, indices


def check_formula_match(query_formulas: Optional[List[Dict[str, int]]],
                       db_formulas: Optional[List[Dict[str, int]]],
                       n_query: int,
                       n_db: int) -> Optional[np.ndarray]:
    """
    Create a mask for formula matching.
    
    Args:
        query_formulas: List of query molecular formulas as dicts
        db_formulas: List of database molecular formulas as dicts
        n_query: Number of queries
        n_db: Number of database entries
    
    Returns:
        Boolean mask array of shape (n_query, n_db), or None if no formulas provided
    """
    if query_formulas is None or db_formulas is None:
        return None
    
    if len(query_formulas) != n_query or len(db_formulas) != n_db:
        raise ValueError("Formula list length mismatch with data")
    
    mask = np.zeros((n_query, n_db), dtype=bool)
    
    for i, q_formula in enumerate(query_formulas):
        for j, db_formula in enumerate(db_formulas):
            # Check if formulas match
            mask[i, j] = (parse_molecular_formula_to_dict(q_formula) == parse_molecular_formula_to_dict(db_formula))
    
    return mask


def get_db_size(data_input: Union[MoleculeInput, SpectrumInput]) -> int:
    """Get the size of database from input"""
    priority_type = data_input.get_priority_type()
    
    if priority_type == 'faiss_index':
        return data_input.faiss_index.ntotal
    elif priority_type == 'embedding':
        emb = data_input.embedding
        if isinstance(emb, torch.Tensor):
            return emb.shape[0]
        return len(emb)
    elif priority_type in ['mol_conf_list', 'smiles_list', 'spec_list']:
        data = data_input.get_data(priority_type)
        return len(data)
    else:
        raise ValueError("Cannot determine database size")


def extract_subset_from_input(data_input: Union[MoleculeInput, SpectrumInput],
                              indices: np.ndarray,
                              is_mol: bool) -> Union[MoleculeInput, SpectrumInput]:
    """
    Extract a subset of data based on indices.
    
    Args:
        data_input: Input data container
        indices: Indices to extract
        is_mol: Whether this is molecule data
    
    Returns:
        New input container with subset data
    """
    priority_type = data_input.get_priority_type()
    
    if is_mol:
        subset_input = MoleculeInput()
        if priority_type == 'embedding':
            emb = data_input.embedding
            if isinstance(emb, torch.Tensor):
                subset_input.embedding = emb[indices]
            else:
                subset_input.embedding = np.array(emb)[indices]
        elif priority_type == 'mol_conf_list':
            mol_conf = data_input.mol_conf_list
            subset_input.mol_conf_list = [mol_conf[i] for i in indices]
        elif priority_type == 'smiles_list':
            smiles = data_input.smiles_list
            subset_input.smiles_list = [smiles[i] for i in indices]
        else:
            raise ValueError(f"Cannot extract subset from {priority_type}")
    else:
        subset_input = SpectrumInput()
        if priority_type == 'embedding':
            emb = data_input.embedding
            if isinstance(emb, torch.Tensor):
                subset_input.embedding = emb[indices]
            else:
                subset_input.embedding = np.array(emb)[indices]
        elif priority_type == 'spec_list':
            spec = data_input.spec_list
            subset_input.spec_list = [spec[i] for i in indices]
        else:
            raise ValueError(f"Cannot extract subset from {priority_type}")
    
    return subset_input

c_scorer = CNMRSimilarityScorer()
h_scorer = HNMRSimilarityScorer()



def _init_worker_rule_based_spec_similarity(query_spec, nmr_type, spec_to_spec_rule_c_weight):
    """初始化工作进程，设置全局数据"""
    global _query_spec, _nmr_type, _spec_to_spec_rule_c_weight
    _query_spec = query_spec
    _nmr_type = nmr_type
    _spec_to_spec_rule_c_weight = spec_to_spec_rule_c_weight

def compute_single_rule_based_spec_similarity(db_spec):
    return rule_based_spec_similarity(
        _query_spec, db_spec, _nmr_type, c_scorer, h_scorer, _spec_to_spec_rule_c_weight
    )


def api_nmrpeak_retrieval(
    # Query data
    query_mol: Optional[MoleculeInput] = None,
    query_spec: Optional[SpectrumInput] = None,
    
    # Database data
    db_mol: Optional[MoleculeInput] = None,
    db_spec: Optional[SpectrumInput] = None,
    
    # Retrieval configuration
    retrieval_type: RetrievalType = RetrievalType.M2S,
    nmr_type: str = 'H',
    retrieval_config: Dict = None,
    batch_size=64, 
    
    # S2M specific parameters
    spec_to_mol_emb_weight: float = 1.0,
    spec_to_spec_emb_weight: float = 0.0,
    spec_to_spec_rule_weight: float = 0.0,
    spec_to_spec_rule_c_weight: float = 0.5,
    use_two_stage: bool = False,
    first_stage_top_k: int = 1000,
    
    # Molecular formula filtering
    query_formulas: Optional[List[str]] = None,
    db_formulas: Optional[List[str]] = None,
    
    # General parameters
    top_k: int = 10,
    use_multiprocess: bool = False,
    chunk_size: int = 1000,
    return_scores: bool = True
) -> Union[Tuple[np.ndarray, np.ndarray], np.ndarray]:
    """
    Unified NMR retrieval API supporting multiple retrieval modes with automatic priority handling.
    
    Args:
        query_mol: MoleculeInput object for query molecules
        query_spec: SpectrumInput object for query spectra
        db_mol: MoleculeInput object for database molecules
        db_spec: SpectrumInput object for database spectra
        retrieval_type: Type of retrieval task (M2M, M2S, S2S, S2M)
        nmr_type: NMR type ('H', 'C', 'CH')
        retrieval_config: Configuration dict with args, task, model for each NMR type
        spec_to_mol_emb_weight: Weight for spec->mol_embedding in S2M
        spec_to_spec_emb_weight: Weight for spec->spec_embedding in S2M
        spec_to_spec_rule_weight: Weight for spec->spec_rule in S2M
        use_two_stage: Whether to use two-stage retrieval for S2M
        first_stage_top_k: Number of candidates in first stage (default: min(1000, db_size))
        query_formulas: List of query molecular formulas as dicts
        db_formulas: List of database molecular formulas as dicts
        top_k: Number of top results to return
        chunk_size: Batch size for processing
        return_scores: Whether to return similarity scores
    
    Returns:
        If return_scores=True: (indices, scores), both shape (N_query, top_k)
        If return_scores=False: indices only, shape (N_query, top_k)
    """
    # Validate inputs
    if retrieval_config is None:
        raise ValueError("retrieval_config must be provided")
    
    if nmr_type not in retrieval_config:
        raise ValueError(f"NMR type '{nmr_type}' not found in retrieval_config")
    
    # change batch_size of retrieval_config args
    retrieval_config[nmr_type]['args'].batch_size = batch_size

    # Validate S2M weights
    if retrieval_type == RetrievalType.S2M:
        weight_sum = spec_to_mol_emb_weight + spec_to_spec_emb_weight + spec_to_spec_rule_weight
        # if not np.isclose(weight_sum, 1.0):
        #     raise ValueError(f"S2M weights must sum to 1.0, got {weight_sum}")
        if weight_sum <= 0:
            raise ValueError(f"S2M weights must sum to greater than 0, got {weight_sum}")
    # Process based on retrieval type
    if retrieval_type == RetrievalType.M2M:
        # Molecule to Molecule retrieval
        if query_mol is None or db_mol is None:
            raise ValueError("M2M requires query_mol and db_mol")
        
        db_type = db_mol.get_priority_type()
        
        # Use FAISS if available
        if db_type == 'faiss_index':
            query_emb = convert_mol_to_embedding(query_mol, nmr_type, retrieval_config)
            scores, indices = faiss_search(query_emb, db_mol.faiss_index, top_k)
        else:
            query_emb = convert_mol_to_embedding(query_mol, nmr_type, retrieval_config)
            db_emb = convert_mol_to_embedding(db_mol, nmr_type, retrieval_config)
            similarities = compute_embedding_based_similarity(query_emb, db_emb, chunk_size)
            
            # Apply formula mask if provided
            if query_formulas is not None and db_formulas is not None:
                formula_mask = check_formula_match(
                    query_formulas, db_formulas, query_emb.shape[0], db_emb.shape[0]
                )
                similarities[~formula_mask] = 0.0
            
            # indices = np.argsort(-similarities, axis=1)[:, :top_k]
            indices = batch_sort(similarities, top_k, use_multiprocess=use_multiprocess)
            scores = np.take_along_axis(similarities, indices, axis=1)
    
    elif retrieval_type == RetrievalType.M2S:
        # Molecule to Spectrum retrieval
        if query_mol is None or db_spec is None:
            raise ValueError("M2S requires query_mol and db_spec")
        
        db_type = db_spec.get_priority_type()
        
        if db_type == 'faiss_index':
            query_emb = convert_mol_to_embedding(query_mol, nmr_type, retrieval_config)
            scores, indices = faiss_search(query_emb, db_spec.faiss_index, top_k)
        else:
            query_emb = convert_mol_to_embedding(query_mol, nmr_type, retrieval_config)
            db_emb = convert_spec_to_embedding(db_spec, nmr_type, retrieval_config)
            similarities = compute_embedding_based_similarity(query_emb, db_emb, chunk_size)
            
            # Apply formula mask if provided
            if query_formulas is not None and db_formulas is not None:
                formula_mask = check_formula_match(
                    query_formulas, db_formulas, query_emb.shape[0], db_emb.shape[0]
                )
                similarities[~formula_mask] = 0.0
            
            # indices = np.argsort(-similarities, axis=1)[:, :top_k]
            indices = batch_sort(similarities, top_k, use_multiprocess=use_multiprocess)
            scores = np.take_along_axis(similarities, indices, axis=1)
    
    elif retrieval_type == RetrievalType.S2S:
        # Spectrum to Spectrum retrieval
        if query_spec is None or db_spec is None:
            raise ValueError("S2S requires query_spec and db_spec")
        
        db_type = db_spec.get_priority_type()
        
        if db_type == 'faiss_index':
            query_emb = convert_spec_to_embedding(query_spec, nmr_type, retrieval_config)
            scores, indices = faiss_search(query_emb, db_spec.faiss_index, top_k)
        else:
            query_emb = convert_spec_to_embedding(query_spec, nmr_type, retrieval_config)
            db_emb = convert_spec_to_embedding(db_spec, nmr_type, retrieval_config)
            similarities = compute_embedding_based_similarity(query_emb, db_emb, chunk_size)
            
            # Apply formula mask if provided
            if query_formulas is not None and db_formulas is not None:
                formula_mask = check_formula_match(
                    query_formulas, db_formulas, query_emb.shape[0], db_emb.shape[0]
                )
                similarities[~formula_mask] = 0.0
            
            # indices = np.argsort(-similarities, axis=1)[:, :top_k]
            indices = batch_sort(similarities, top_k, use_multiprocess=use_multiprocess)
            scores = np.take_along_axis(similarities, indices, axis=1)
    
    elif retrieval_type == RetrievalType.S2M:
        # c_scorer = CNMRSimilarityScorer()
        # h_scorer = HNMRSimilarityScorer()
        # Spectrum to Molecule retrieval
        if query_spec is None or (db_mol is None and db_spec is None):
            raise ValueError("S2M requires query_spec and (db_mol or db_spec)")
        
        # Get query spectrum embedding
        query_spec_emb = convert_spec_to_embedding(query_spec, nmr_type, retrieval_config)
        n_query = query_spec_emb.shape[0]
        
        # Two-stage retrieval
        if use_two_stage:
            db_mol_type = db_mol.get_priority_type()
            # Get database size
            db_size = get_db_size(db_mol)
            # Stage 1: Use spec->mol_emb only to get candidates
            if db_mol_type == 'faiss_index':
                # db_size = db_mol.faiss_index.ntotal
                stage1_k = min(first_stage_top_k, db_size)
                
                mol_scores, stage1_indices = faiss_search(query_spec_emb, db_mol.faiss_index, stage1_k)
                
                # For FAISS, cannot extract embeddings for reranking
                # Check if we have other data formats available
                if db_mol.embedding is not None or db_mol.mol_conf_list is not None or db_mol.smiles_list is not None:
                    # Extract subset for stage 2
                    db_mol_subset = extract_subset_from_input(db_mol, stage1_indices[0], is_mol=True)
                    
                    # Also extract spec subset if needed
                    if db_spec is not None and (spec_to_spec_emb_weight > 0 or spec_to_spec_rule_weight > 0):
                        db_spec_subset = extract_subset_from_input(db_spec, stage1_indices[0], is_mol=False)
                    else:
                        db_spec_subset = None
                    
                    # Continue to stage 2 with subset
                    # (Implementation below for non-FAISS case will handle this)
                else:
                    # No other format, just return stage 1 results
                    final_top_k = min(top_k, stage1_k)
                    indices = stage1_indices[:, :final_top_k]
                    scores = mol_scores[:, :final_top_k]
                    
                    if return_scores:
                        return indices, scores
                    else:
                        return indices
            

            
            # Stage 1: Spec->Mol embedding similarity
            if db_mol_type == 'faiss_index' and (db_mol.embedding is None and db_mol.mol_conf_list is None):
                # Already handled above
                pass
            else:
                db_mol_emb = convert_mol_to_embedding(db_mol, nmr_type, retrieval_config)
                mol_similarities = compute_embedding_based_similarity(
                    query_spec_emb, db_mol_emb, chunk_size
                )
                
                # Determine first stage top_k
                stage1_k = min(first_stage_top_k, db_size)
                
                # Get stage 1 candidates
                # stage1_indices = np.argsort(-mol_similarities, axis=1)[:, :stage1_k]
                stage1_indices = batch_sort(mol_similarities, stage1_k, use_multiprocess=use_multiprocess)
                
                # Stage 2: Hybrid scoring on candidates only
                combined_similarities = np.zeros((n_query, stage1_k), dtype=np.float32)
                
                # For each query, compute hybrid scores for its candidates
                for q_idx in range(n_query):
                    candidate_indices = stage1_indices[q_idx]
                    
                    # 1. Spec->Mol embedding (already computed)
                    mol_sim = mol_similarities[q_idx, candidate_indices]
                    combined_similarities[q_idx] = mol_sim * spec_to_mol_emb_weight
                    
                    # 2. Spec->Spec embedding similarity
                    if spec_to_spec_emb_weight > 0:
                        if db_spec is None:
                            raise ValueError("Two-stage S2M with spec_to_spec_emb_weight>0 requires db_spec")
                        
                        # Extract subset
                        db_spec_subset = extract_subset_from_input(db_spec, candidate_indices, is_mol=False)
                        db_spec_emb_subset = convert_spec_to_embedding(db_spec_subset, nmr_type, retrieval_config)
                        
                        # Compute similarity for this query with candidate spectra
                        query_single = query_spec_emb[q_idx:q_idx+1]
                        spec_emb_sim = compute_embedding_based_similarity(
                            query_single, db_spec_emb_subset, chunk_size
                        )[0]
                        combined_similarities[q_idx] += spec_emb_sim * spec_to_spec_emb_weight
                    
                    # 3. Spec->Spec rule-based similarity
                    if spec_to_spec_rule_weight > 0:

                        if db_spec is None:
                            raise ValueError("Two-stage S2M with spec_to_spec_rule_weight>0 requires db_spec")
                        
                        # query_spec_type = query_spec.get_priority_type()
                        # db_spec_type = db_spec.get_priority_type()
                        
                        if not query_spec.spec_list:
                            raise ValueError("Rule-based similarity requires query_spec to have spec_list")
                        if not db_spec.spec_list:
                            raise ValueError("Rule-based similarity requires db_spec to have spec_list")
                        
                        # Get subset of spectra for candidates
                        query_spec_data = query_spec.spec_list[q_idx]
                        db_specs_subset = [db_spec.spec_list[i] for i in candidate_indices]
                        
                        # Compute rule-based similarity
                        for local_idx, db_idx in enumerate(candidate_indices):
                            rule_sim = rule_based_spec_similarity(query_spec_data, db_specs_subset[local_idx], nmr_type, c_scorer, h_scorer, spec_to_spec_rule_c_weight)
                            combined_similarities[q_idx, local_idx] += rule_sim * spec_to_spec_rule_weight
                
                # Apply formula mask on candidates if provided
                if query_formulas is not None and db_formulas is not None:
                    for q_idx in range(n_query):
                        candidate_indices = stage1_indices[q_idx]
                        q_formula = query_formulas[q_idx]
                        for local_idx, db_idx in enumerate(candidate_indices):
                            if parse_molecular_formula_to_dict(q_formula) != parse_molecular_formula_to_dict(db_formulas[db_idx]):
                                combined_similarities[q_idx, local_idx] = 0.0
                
                # Get final top_k from reranked candidates
                final_top_k = min(top_k, stage1_k)
                # local_indices = np.argsort(-combined_similarities, axis=1)[:, :final_top_k]
                local_indices = batch_sort(combined_similarities, final_top_k, use_multiprocess=use_multiprocess)
                
                # Convert local indices back to global indices
                indices = np.zeros((n_query, final_top_k), dtype=np.int64)
                scores = np.zeros((n_query, final_top_k), dtype=np.float32)
                for q_idx in range(n_query):
                    indices[q_idx] = stage1_indices[q_idx, local_indices[q_idx]]
                    scores[q_idx] = combined_similarities[q_idx, local_indices[q_idx]]
        
        else:
            # Single-stage: Full hybrid scoring
            combined_similarities = None
            # db_size = get_db_size(db_mol)
            
            # 1. Spec to Mol embedding similarity
            if spec_to_mol_emb_weight > 0:
                print("Calculating spec to mol embedding similarity...")
                if db_mol is None:
                    raise ValueError("S2M with spec_to_mol_emb_weight>0 requires db_mol")
        
                db_mol_type = db_mol.get_priority_type()

                if db_mol_type == 'faiss_index':
                    mol_scores, _ = faiss_search(query_spec_emb, db_mol.faiss_index, db_mol.faiss_index.ntotal)
                    mol_similarities = mol_scores
                else:
                    db_mol_emb = convert_mol_to_embedding(db_mol, nmr_type, retrieval_config)
                    mol_similarities = compute_embedding_based_similarity(
                        query_spec_emb, db_mol_emb, chunk_size
                    )
                combined_similarities = mol_similarities * spec_to_mol_emb_weight

            # 2. Spec to Spec embedding similarity
            if spec_to_spec_emb_weight > 0:
                print("Calculating spec to spec embedding similarity...")
                if db_spec is None:
                    raise ValueError("S2M with spec_to_spec_emb_weight>0 requires db_spec")
                
                db_spec_type = db_spec.get_priority_type()
                if db_spec_type == 'faiss_index':
                    spec_emb_scores, _ = faiss_search(query_spec_emb, db_spec.faiss_index, db_spec.faiss_index.ntotal)
                    spec_emb_similarities = spec_emb_scores
                else:
                    db_spec_emb = convert_spec_to_embedding(db_spec, nmr_type, retrieval_config)
                    spec_emb_similarities = compute_embedding_based_similarity(
                        query_spec_emb, db_spec_emb, chunk_size
                    )
                
                if combined_similarities is None:
                    combined_similarities = spec_emb_similarities * spec_to_spec_emb_weight
                else:
                    combined_similarities += spec_emb_similarities * spec_to_spec_emb_weight
            
            # 3. Spec to Spec rule-based similarity
            if spec_to_spec_rule_weight > 0:
                print("Calculating spec to spec rule-based similarity...")
                if db_spec is None:
                    raise ValueError("S2M with spec_to_spec_rule_weight>0 requires db_spec")
                
                if not query_spec.spec_list:
                    raise ValueError("Rule-based similarity requires query_spec to have spec_list")
                if not db_spec.spec_list:
                    raise ValueError("Rule-based similarity requires db_spec to have spec_list")
        
                query_specs = query_spec.spec_list
                db_specs = db_spec.spec_list
                spec_rule_similarities = compute_rule_based_similarity(
                    query_specs, db_specs, chunk_size, nmr_type, c_scorer, h_scorer, spec_to_spec_rule_c_weight, use_multiprocess
                )
                
                if combined_similarities is None:
                    combined_similarities = spec_rule_similarities * spec_to_spec_rule_weight
                else:
                    combined_similarities += spec_rule_similarities * spec_to_spec_rule_weight
            
            similarities = combined_similarities
            # Apply formula mask if provided
            if query_formulas is not None and db_formulas is not None:
                n_db = similarities.shape[1]
                formula_mask = check_formula_match(
                    query_formulas, db_formulas, n_query, n_db
                )
                similarities[~formula_mask] = 0.0
            
            # Get top-k
            indices = batch_sort(similarities, top_k, use_multiprocess=use_multiprocess)
            scores = np.take_along_axis(similarities, indices, axis=1)
    
    else:
        raise ValueError(f"Unknown retrieval type: {retrieval_type}")
    
    if return_scores:
        return indices, scores
    else:
        return indices

from nmrpeak.data import ListDataset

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

def get_spec_dataset(spec_dataset, args, spec_encoder_dictionary):

    # Prepend and append tokens function
    def PrependAndAppend(dataset, pre_token, app_token):
        dataset = PrependTokenDataset(dataset, pre_token)
        return AppendTokenDataset(dataset, app_token)

    spec_dataset = TokenizedNmrDataset(
        spec_dataset,
        use_cnmr=args.use_cnmr,
        use_hnmr=args.use_hnmr,
        use_h_nh=args.use_h_nh,
        use_h_jvalue=args.use_h_jvalue,
        use_h_category=args.use_h_category,
        use_range_shift=args.use_range_shift,
        use_formula=args.use_formula,
        use_spec_end_token=args.use_spec_end_token,
    )

    spec_dataset = TokenizeDataset(
            spec_dataset,
            spec_encoder_dictionary,
            max_seq_len=args.max_seq_len
    )

    spec_dataset = PrependAndAppend(
        spec_dataset, spec_encoder_dictionary.bos(), spec_encoder_dictionary.eos()
    )

    nest_dataset = NestedDictionaryDataset(
        {
            "spec": {
                "src_tokens": RightPadDataset(
                    spec_dataset,
                    pad_idx=spec_encoder_dictionary.pad(),
                ),
            },
        },    
    )
    return nest_dataset

import torch
import argparse
from nmrpeak.tasks.spec_trans_mol import SpecTransMolTask
from unicore import checkpoint_utils, distributed_utils, options, utils
from unicore.data import Dictionary
import numpy as np
import os
from pathlib import Path

def nmrpeak_generation(spec_list=None, args=None, task=None, model=None):
    if args.share_embedding:
        spec_encoder_dictionary = Dictionary.load(os.path.join(args.dict_path, 'bart/total_dict.txt'))
    else:
        spec_encoder_dictionary = Dictionary.load(os.path.join(args.dict_path, 'bart/condition_dict.txt'))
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

    pred_seqs_list = []
    for i, sample in enumerate(itr):
        sample = utils.move_to_cuda(sample) if use_cuda else sample
        pred_seqs, scores, targets = model.generate_(
            sample, 
            max_len=160, 
            beam_size=args.beam_size, 
            temperature=3.0, 
            use_beam_search=True
        )
        pred_seqs_list.append(pred_seqs)
        print(f'Finished batch nmrpeak_generation {i+1} / {len(itr)}', end='\r')
    return pred_seqs_list


def get_generation_task(generation_weight_path, namespace_obj):

    # Set up the arguments from the provided namespace
    args = argparse.Namespace(**namespace_obj.__dict__)
    args.distributed_world_size = 1
    
    # Set up the task and model
    nmrtask = SpecTransMolTask.setup_task(args)
    # Load pretrained model weights
    pretrain = torch.load(generation_weight_path, weights_only=False)
    model_states = pretrain['model']
    
    model = nmrtask.build_model(args)
    model.load_state_dict(model_states, strict=True)

    return args, nmrtask, model


def get_generation_config(dict_path, nmr_type=None, base_dir=None, generation_weight_dir=None):
    generation_weight_path_H = '/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/spec_trans_mol/si_0820/c0_h1_nh1_j1_t1_r0_f0_e1/lr3e-4_bs16_gpu8_spec_trans_mol_bart_base_spec_trans_mol_60000_1000000/checkpoint_best.pt'
    generation_namespace_obj_H = argparse.Namespace(no_progress_bar=False, log_interval=1000, log_format='simple', tensorboard_logdir='/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/spec_trans_mol/si_0820/c0_h1_nh1_j1_t1_r0_f0_e1/lr3e-4_bs16_gpu8_spec_trans_mol_bart_base_spec_trans_mol_60000_1000000/tsb', wandb_project='', wandb_name='', seed=1, cpu=False, fp16=True, bf16=False, bf16_sr=False, allreduce_fp32_grad=False, fp16_no_flatten_grads=False, fp16_init_scale=4, fp16_scale_window=256, fp16_scale_tolerance=0.0, min_loss_scale=0.0001, threshold_loss_scale=None, user_dir='./unimol', empty_cache_freq=0, all_gather_list_size=16384, suppress_crashes=False, profile=False, ema_decay=-1.0, validate_with_ema=False, loss='spec_trans_mol', optimizer='adam', lr_scheduler='polynomial_decay', task='spec_trans_mol', num_workers=8, skip_invalid_size_inputs_valid_test=False, batch_size=16, required_batch_size_multiple=1, data_buffer_size=10, train_subset='train', valid_subset='valid,test', validate_interval=1, validate_interval_updates=10000, validate_after_updates=0, fixed_validation_seed=None, disable_validation=False, batch_size_valid=16, max_valid_steps=None, curriculum=0, distributed_world_size=8, distributed_rank=0, distributed_backend='nccl', distributed_init_method='env://', distributed_port=-1, device_id=0, distributed_no_spawn=True, ddp_backend='c10d', bucket_cap_mb=25, fix_batches_to_gpus=False, find_unused_parameters=False, fast_stat_sync=False, broadcast_buffers=False, nprocs_per_node=8, arch='spec_trans_mol_bart_base', max_epoch=0, max_update=1000000, stop_time_hours=0, clip_norm=1.0, per_sample_clip_norm=0, update_freq=[1], lr=[0.0003], stop_min_lr=-1, save_dir='/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/spec_trans_mol/si_0820/c0_h1_nh1_j1_t1_r0_f0_e1/lr3e-4_bs16_gpu8_spec_trans_mol_bart_base_spec_trans_mol_60000_1000000', tmp_save_dir='./', restore_file='checkpoint_last.pt', finetune_from_model=None, load_from_ema=False, reset_dataloader=False, reset_lr_scheduler=False, reset_meters=False, reset_optimizer=False, optimizer_overrides='{}', save_interval=1, save_interval_updates=10000, keep_interval_updates=1, keep_last_epochs=1, keep_best_checkpoints=-1, no_save=False, no_epoch_checkpoints=True, no_last_checkpoints=False, no_save_optimizer_state=False, best_checkpoint_metric='sentence_acc', maximize_best_checkpoint_metric=True, patience=-1, checkpoint_suffix='', distance_loss=1.0, data='/fs_mol/fjxu/proj_data/Spectra/NMR/si_0820/lmdb_dataset', task_name=None, no_shuffle=False, dict_name='dict.txt', share_embedding=True, shift_length=2795, max_seq_len=512, use_cnmr=False, use_hnmr=True, use_h_nh=True, use_h_jvalue=True, use_h_category=True, use_range_shift=False, use_formula=False, use_spec_end_token=True, adam_betas='(0.9, 0.99)', adam_eps=1e-06, weight_decay=0.0, force_anneal=None, warmup_updates=60000, warmup_ratio=-1.0, end_learning_rate=0.0, power=1.0, total_num_update=1000000, no_seed_provided=False)
    generation_namespace_obj_H.dict_path = dict_path

    generation_weight_path_HF = '/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/spec_trans_mol/si_0820/c0_h1_nh1_j1_t1_r0_f1_e1/lr3e-4_bs16_gpu8_spec_trans_mol_bart_base_spec_trans_mol_60000_1000000/checkpoint_best.pt'
    generation_namespace_obj_HF = argparse.Namespace(no_progress_bar=False, log_interval=1000, log_format='simple', tensorboard_logdir='/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/spec_trans_mol/si_0820/c0_h1_nh1_j1_t1_r0_f1_e1/lr3e-4_bs16_gpu8_spec_trans_mol_bart_base_spec_trans_mol_60000_1000000/tsb', wandb_project='', wandb_name='', seed=1, cpu=False, fp16=True, bf16=False, bf16_sr=False, allreduce_fp32_grad=False, fp16_no_flatten_grads=False, fp16_init_scale=4, fp16_scale_window=256, fp16_scale_tolerance=0.0, min_loss_scale=0.0001, threshold_loss_scale=None, user_dir='./unimol', empty_cache_freq=0, all_gather_list_size=16384, suppress_crashes=False, profile=False, ema_decay=-1.0, validate_with_ema=False, loss='spec_trans_mol', optimizer='adam', lr_scheduler='polynomial_decay', task='spec_trans_mol', num_workers=8, skip_invalid_size_inputs_valid_test=False, batch_size=16, required_batch_size_multiple=1, data_buffer_size=10, train_subset='train', valid_subset='valid,test', validate_interval=1, validate_interval_updates=10000, validate_after_updates=0, fixed_validation_seed=None, disable_validation=False, batch_size_valid=16, max_valid_steps=None, curriculum=0, distributed_world_size=8, distributed_rank=0, distributed_backend='nccl', distributed_init_method='env://', distributed_port=-1, device_id=0, distributed_no_spawn=True, ddp_backend='c10d', bucket_cap_mb=25, fix_batches_to_gpus=False, find_unused_parameters=False, fast_stat_sync=False, broadcast_buffers=False, nprocs_per_node=8, arch='spec_trans_mol_bart_base', max_epoch=0, max_update=1000000, stop_time_hours=0, clip_norm=1.0, per_sample_clip_norm=0, update_freq=[1], lr=[0.0003], stop_min_lr=-1, save_dir='/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/spec_trans_mol/si_0820/c0_h1_nh1_j1_t1_r0_f1_e1/lr3e-4_bs16_gpu8_spec_trans_mol_bart_base_spec_trans_mol_60000_1000000', tmp_save_dir='./', restore_file='checkpoint_last.pt', finetune_from_model=None, load_from_ema=False, reset_dataloader=False, reset_lr_scheduler=False, reset_meters=False, reset_optimizer=False, optimizer_overrides='{}', save_interval=1, save_interval_updates=10000, keep_interval_updates=1, keep_last_epochs=1, keep_best_checkpoints=-1, no_save=False, no_epoch_checkpoints=True, no_last_checkpoints=False, no_save_optimizer_state=False, best_checkpoint_metric='sentence_acc', maximize_best_checkpoint_metric=True, patience=-1, checkpoint_suffix='', distance_loss=1.0, data='/fs_mol/fjxu/proj_data/Spectra/NMR/si_0820/lmdb_dataset', task_name=None, no_shuffle=False, dict_name='dict.txt', share_embedding=True, shift_length=2795, max_seq_len=512, use_cnmr=False, use_hnmr=True, use_h_nh=True, use_h_jvalue=True, use_h_category=True, use_range_shift=False, use_formula=True, use_spec_end_token=True, adam_betas='(0.9, 0.99)', adam_eps=1e-06, weight_decay=0.0, force_anneal=None, warmup_updates=60000, warmup_ratio=-1.0, end_learning_rate=0.0, power=1.0, total_num_update=1000000, no_seed_provided=False)
    generation_namespace_obj_HF.dict_path = dict_path

    generation_weight_path_C = '/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/spec_trans_mol/si_0820/c1_h0_nh0_j0_t0_r0_f0_e1/lr3e-4_bs16_gpu8_spec_trans_mol_bart_base_spec_trans_mol_60000_1000000/checkpoint_best.pt'
    generation_namespace_obj_C = argparse.Namespace(no_progress_bar=False, log_interval=1000, log_format='simple', tensorboard_logdir='/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/spec_trans_mol/si_0820/c1_h0_nh0_j0_t0_r0_f0_e1/lr3e-4_bs16_gpu8_spec_trans_mol_bart_base_spec_trans_mol_60000_1000000/tsb', wandb_project='', wandb_name='', seed=1, cpu=False, fp16=True, bf16=False, bf16_sr=False, allreduce_fp32_grad=False, fp16_no_flatten_grads=False, fp16_init_scale=4, fp16_scale_window=256, fp16_scale_tolerance=0.0, min_loss_scale=0.0001, threshold_loss_scale=None, user_dir='./unimol', empty_cache_freq=0, all_gather_list_size=16384, suppress_crashes=False, profile=False, ema_decay=-1.0, validate_with_ema=False, loss='spec_trans_mol', optimizer='adam', lr_scheduler='polynomial_decay', task='spec_trans_mol', num_workers=8, skip_invalid_size_inputs_valid_test=False, batch_size=16, required_batch_size_multiple=1, data_buffer_size=10, train_subset='train', valid_subset='valid,test', validate_interval=1, validate_interval_updates=10000, validate_after_updates=0, fixed_validation_seed=None, disable_validation=False, batch_size_valid=16, max_valid_steps=None, curriculum=0, distributed_world_size=8, distributed_rank=0, distributed_backend='nccl', distributed_init_method='env://', distributed_port=-1, device_id=0, distributed_no_spawn=True, ddp_backend='c10d', bucket_cap_mb=25, fix_batches_to_gpus=False, find_unused_parameters=False, fast_stat_sync=False, broadcast_buffers=False, nprocs_per_node=8, arch='spec_trans_mol_bart_base', max_epoch=0, max_update=1000000, stop_time_hours=0, clip_norm=1.0, per_sample_clip_norm=0, update_freq=[1], lr=[0.0003], stop_min_lr=-1, save_dir='/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/spec_trans_mol/si_0820/c1_h0_nh0_j0_t0_r0_f0_e1/lr3e-4_bs16_gpu8_spec_trans_mol_bart_base_spec_trans_mol_60000_1000000', tmp_save_dir='./', restore_file='checkpoint_last.pt', finetune_from_model=None, load_from_ema=False, reset_dataloader=False, reset_lr_scheduler=False, reset_meters=False, reset_optimizer=False, optimizer_overrides='{}', save_interval=1, save_interval_updates=10000, keep_interval_updates=1, keep_last_epochs=1, keep_best_checkpoints=-1, no_save=False, no_epoch_checkpoints=True, no_last_checkpoints=False, no_save_optimizer_state=False, best_checkpoint_metric='sentence_acc', maximize_best_checkpoint_metric=True, patience=-1, checkpoint_suffix='', distance_loss=1.0, data='/fs_mol/fjxu/proj_data/Spectra/NMR/si_0820/lmdb_dataset', task_name=None, no_shuffle=False, dict_name='dict.txt', share_embedding=True, shift_length=2795, max_seq_len=512, use_cnmr=True, use_hnmr=False, use_h_nh=False, use_h_jvalue=False, use_h_category=False, use_range_shift=False, use_formula=False, use_spec_end_token=True, adam_betas='(0.9, 0.99)', adam_eps=1e-06, weight_decay=0.0, force_anneal=None, warmup_updates=60000, warmup_ratio=-1.0, end_learning_rate=0.0, power=1.0, total_num_update=1000000, no_seed_provided=False)
    generation_namespace_obj_C.dict_path = dict_path

    generation_weight_path_CF = '/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/spec_trans_mol/si_0820/c1_h0_nh0_j0_t0_r0_f1_e1/lr3e-4_bs16_gpu8_spec_trans_mol_bart_base_spec_trans_mol_60000_1000000/checkpoint_best.pt'
    generation_namespace_obj_CF = argparse.Namespace(no_progress_bar=False, log_interval=1000, log_format='simple', tensorboard_logdir='/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/spec_trans_mol/si_0820/c1_h0_nh0_j0_t0_r0_f1_e1/lr3e-4_bs16_gpu8_spec_trans_mol_bart_base_spec_trans_mol_60000_1000000/tsb', wandb_project='', wandb_name='', seed=1, cpu=False, fp16=True, bf16=False, bf16_sr=False, allreduce_fp32_grad=False, fp16_no_flatten_grads=False, fp16_init_scale=4, fp16_scale_window=256, fp16_scale_tolerance=0.0, min_loss_scale=0.0001, threshold_loss_scale=None, user_dir='./unimol', empty_cache_freq=0, all_gather_list_size=16384, suppress_crashes=False, profile=False, ema_decay=-1.0, validate_with_ema=False, loss='spec_trans_mol', optimizer='adam', lr_scheduler='polynomial_decay', task='spec_trans_mol', num_workers=8, skip_invalid_size_inputs_valid_test=False, batch_size=16, required_batch_size_multiple=1, data_buffer_size=10, train_subset='train', valid_subset='valid,test', validate_interval=1, validate_interval_updates=10000, validate_after_updates=0, fixed_validation_seed=None, disable_validation=False, batch_size_valid=16, max_valid_steps=None, curriculum=0, distributed_world_size=8, distributed_rank=0, distributed_backend='nccl', distributed_init_method='env://', distributed_port=-1, device_id=0, distributed_no_spawn=True, ddp_backend='c10d', bucket_cap_mb=25, fix_batches_to_gpus=False, find_unused_parameters=False, fast_stat_sync=False, broadcast_buffers=False, nprocs_per_node=8, arch='spec_trans_mol_bart_base', max_epoch=0, max_update=1000000, stop_time_hours=0, clip_norm=1.0, per_sample_clip_norm=0, update_freq=[1], lr=[0.0003], stop_min_lr=-1, save_dir='/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/spec_trans_mol/si_0820/c1_h0_nh0_j0_t0_r0_f1_e1/lr3e-4_bs16_gpu8_spec_trans_mol_bart_base_spec_trans_mol_60000_1000000', tmp_save_dir='./', restore_file='checkpoint_last.pt', finetune_from_model=None, load_from_ema=False, reset_dataloader=False, reset_lr_scheduler=False, reset_meters=False, reset_optimizer=False, optimizer_overrides='{}', save_interval=1, save_interval_updates=10000, keep_interval_updates=1, keep_last_epochs=1, keep_best_checkpoints=-1, no_save=False, no_epoch_checkpoints=True, no_last_checkpoints=False, no_save_optimizer_state=False, best_checkpoint_metric='sentence_acc', maximize_best_checkpoint_metric=True, patience=-1, checkpoint_suffix='', distance_loss=1.0, data='/fs_mol/fjxu/proj_data/Spectra/NMR/si_0820/lmdb_dataset', task_name=None, no_shuffle=False, dict_name='dict.txt', share_embedding=True, shift_length=2795, max_seq_len=512, use_cnmr=True, use_hnmr=False, use_h_nh=False, use_h_jvalue=False, use_h_category=False, use_range_shift=False, use_formula=True, use_spec_end_token=True, adam_betas='(0.9, 0.99)', adam_eps=1e-06, weight_decay=0.0, force_anneal=None, warmup_updates=60000, warmup_ratio=-1.0, end_learning_rate=0.0, power=1.0, total_num_update=1000000, no_seed_provided=False)
    generation_namespace_obj_CF.dict_path = dict_path

    generation_weight_path_CH = '/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/spec_trans_mol/si_0820/c1_h1_nh1_j1_t1_r0_f0_e1/lr3e-4_bs16_gpu8_spec_trans_mol_bart_base_spec_trans_mol_60000_1000000/checkpoint_best.pt'
    generation_namespace_obj_CH = argparse.Namespace(no_progress_bar=False, log_interval=1000, log_format='simple', tensorboard_logdir='/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/spec_trans_mol/si_0820/c1_h1_nh1_j1_t1_r0_f0_e1/lr3e-4_bs16_gpu8_spec_trans_mol_bart_base_spec_trans_mol_60000_1000000/tsb', wandb_project='', wandb_name='', seed=1, cpu=False, fp16=True, bf16=False, bf16_sr=False, allreduce_fp32_grad=False, fp16_no_flatten_grads=False, fp16_init_scale=4, fp16_scale_window=256, fp16_scale_tolerance=0.0, min_loss_scale=0.0001, threshold_loss_scale=None, user_dir='./unimol', empty_cache_freq=0, all_gather_list_size=16384, suppress_crashes=False, profile=False, ema_decay=-1.0, validate_with_ema=False, loss='spec_trans_mol', optimizer='adam', lr_scheduler='polynomial_decay', task='spec_trans_mol', num_workers=8, skip_invalid_size_inputs_valid_test=False, batch_size=16, required_batch_size_multiple=1, data_buffer_size=10, train_subset='train', valid_subset='valid,test', validate_interval=1, validate_interval_updates=10000, validate_after_updates=0, fixed_validation_seed=None, disable_validation=False, batch_size_valid=16, max_valid_steps=None, curriculum=0, distributed_world_size=8, distributed_rank=0, distributed_backend='nccl', distributed_init_method='env://', distributed_port=-1, device_id=0, distributed_no_spawn=True, ddp_backend='c10d', bucket_cap_mb=25, fix_batches_to_gpus=False, find_unused_parameters=False, fast_stat_sync=False, broadcast_buffers=False, nprocs_per_node=8, arch='spec_trans_mol_bart_base', max_epoch=0, max_update=1000000, stop_time_hours=0, clip_norm=1.0, per_sample_clip_norm=0, update_freq=[1], lr=[0.0003], stop_min_lr=-1, save_dir='/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/spec_trans_mol/si_0820/c1_h1_nh1_j1_t1_r0_f0_e1/lr3e-4_bs16_gpu8_spec_trans_mol_bart_base_spec_trans_mol_60000_1000000', tmp_save_dir='./', restore_file='checkpoint_last.pt', finetune_from_model=None, load_from_ema=False, reset_dataloader=False, reset_lr_scheduler=False, reset_meters=False, reset_optimizer=False, optimizer_overrides='{}', save_interval=1, save_interval_updates=10000, keep_interval_updates=1, keep_last_epochs=1, keep_best_checkpoints=-1, no_save=False, no_epoch_checkpoints=True, no_last_checkpoints=False, no_save_optimizer_state=False, best_checkpoint_metric='sentence_acc', maximize_best_checkpoint_metric=True, patience=-1, checkpoint_suffix='', distance_loss=1.0, data='/fs_mol/fjxu/proj_data/Spectra/NMR/si_0820/lmdb_dataset', task_name=None, no_shuffle=False, dict_name='dict.txt', share_embedding=True, shift_length=2795, max_seq_len=512, use_cnmr=True, use_hnmr=True, use_h_nh=True, use_h_jvalue=True, use_h_category=True, use_range_shift=False, use_formula=False, use_spec_end_token=True, adam_betas='(0.9, 0.99)', adam_eps=1e-06, weight_decay=0.0, force_anneal=None, warmup_updates=60000, warmup_ratio=-1.0, end_learning_rate=0.0, power=1.0, total_num_update=1000000, no_seed_provided=False)
    generation_namespace_obj_CH.dict_path = dict_path

    generation_weight_path_CHF = '/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/spec_trans_mol/si_0820/c1_h1_nh1_j1_t1_r0_f1_e1/lr3e-4_bs16_gpu8_spec_trans_mol_bart_base_spec_trans_mol_60000_1000000/checkpoint_best.pt'
    generation_namespace_obj_CHF = argparse.Namespace(no_progress_bar=False, log_interval=1000, log_format='simple', tensorboard_logdir='/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/spec_trans_mol/si_0820/c1_h1_nh1_j1_t1_r0_f1_e1/lr3e-4_bs16_gpu8_spec_trans_mol_bart_base_spec_trans_mol_60000_1000000/tsb', wandb_project='', wandb_name='', seed=1, cpu=False, fp16=True, bf16=False, bf16_sr=False, allreduce_fp32_grad=False, fp16_no_flatten_grads=False, fp16_init_scale=4, fp16_scale_window=256, fp16_scale_tolerance=0.0, min_loss_scale=0.0001, threshold_loss_scale=None, user_dir='./unimol', empty_cache_freq=0, all_gather_list_size=16384, suppress_crashes=False, profile=False, ema_decay=-1.0, validate_with_ema=False, loss='spec_trans_mol', optimizer='adam', lr_scheduler='polynomial_decay', task='spec_trans_mol', num_workers=8, skip_invalid_size_inputs_valid_test=False, batch_size=16, required_batch_size_multiple=1, data_buffer_size=10, train_subset='train', valid_subset='valid,test', validate_interval=1, validate_interval_updates=10000, validate_after_updates=0, fixed_validation_seed=None, disable_validation=False, batch_size_valid=16, max_valid_steps=None, curriculum=0, distributed_world_size=8, distributed_rank=0, distributed_backend='nccl', distributed_init_method='env://', distributed_port=-1, device_id=0, distributed_no_spawn=True, ddp_backend='c10d', bucket_cap_mb=25, fix_batches_to_gpus=False, find_unused_parameters=False, fast_stat_sync=False, broadcast_buffers=False, nprocs_per_node=8, arch='spec_trans_mol_bart_base', max_epoch=0, max_update=1000000, stop_time_hours=0, clip_norm=1.0, per_sample_clip_norm=0, update_freq=[1], lr=[0.0003], stop_min_lr=-1, save_dir='/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/spec_trans_mol/si_0820/c1_h1_nh1_j1_t1_r0_f1_e1/lr3e-4_bs16_gpu8_spec_trans_mol_bart_base_spec_trans_mol_60000_1000000', tmp_save_dir='./', restore_file='checkpoint_last.pt', finetune_from_model=None, load_from_ema=False, reset_dataloader=False, reset_lr_scheduler=False, reset_meters=False, reset_optimizer=False, optimizer_overrides='{}', save_interval=1, save_interval_updates=10000, keep_interval_updates=1, keep_last_epochs=1, keep_best_checkpoints=-1, no_save=False, no_epoch_checkpoints=True, no_last_checkpoints=False, no_save_optimizer_state=False, best_checkpoint_metric='sentence_acc', maximize_best_checkpoint_metric=True, patience=-1, checkpoint_suffix='', distance_loss=1.0, data='/fs_mol/fjxu/proj_data/Spectra/NMR/si_0820/lmdb_dataset', task_name=None, no_shuffle=False, dict_name='dict.txt', share_embedding=True, shift_length=2795, max_seq_len=512, use_cnmr=True, use_hnmr=True, use_h_nh=True, use_h_jvalue=True, use_h_category=True, use_range_shift=False, use_formula=True, use_spec_end_token=True, adam_betas='(0.9, 0.99)', adam_eps=1e-06, weight_decay=0.0, force_anneal=None, warmup_updates=60000, warmup_ratio=-1.0, end_learning_rate=0.0, power=1.0, total_num_update=1000000, no_seed_provided=False)
    generation_namespace_obj_CHF.dict_path = dict_path

    generation_config = {
        'H': {
            'generation_weight_path': generation_weight_path_H,
            'namespace_obj': generation_namespace_obj_H  
        },
        'HF': {
            'generation_weight_path': generation_weight_path_HF,
            'namespace_obj': generation_namespace_obj_HF  
        },
        'C': {
            'generation_weight_path': generation_weight_path_C,
            'namespace_obj': generation_namespace_obj_C  
        },
        'CF': {
            'generation_weight_path': generation_weight_path_CF,
            'namespace_obj': generation_namespace_obj_CF  
        },
        'CH': {
            'generation_weight_path': generation_weight_path_CH,
            'namespace_obj': generation_namespace_obj_CH  
        },
        'CHF': {
            'generation_weight_path': generation_weight_path_CHF,
            'namespace_obj': generation_namespace_obj_CHF  
        },

    }
    if nmr_type:
        generation_config = {nmr_type: generation_config[nmr_type]}

    for nmr_type in generation_config.keys():
        if generation_weight_dir:
            path_dir = Path(base_dir) / 'generation' / 'all_weights' / generation_weight_dir / nmr_type
            pt_paths = list(path_dir.glob('**/*.pt'))
            generation_config[nmr_type]['generation_weight_path'] = pt_paths[0]

        generation_weight_path = generation_config[nmr_type]['generation_weight_path']
        namespace_obj = generation_config[nmr_type]['namespace_obj']
        
        args, task, model = get_generation_task(generation_weight_path, namespace_obj)
        
        # Add args, task, and models to the generation_config
        generation_config[nmr_type]['args'] = args
        generation_config[nmr_type]['task'] = task
        generation_config[nmr_type]['model'] = model
    
    return generation_config

import torch
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from nmrpeak.utils.transform_token import parse_molecular_formula_to_dict
from nmrpeak.utils.process_mol import smi2mol, mol2conf, get_molecules_conf

def rerank_gen(
                query_spec=None,
                db_mol=None, 
                db_spec=None,
                formula=None,
                nmr_type='C',
                batch_size=16,
                use_valid_filter=True, 
                use_unique_filter=False, 
                use_formula_filter=False, 
                use_nmrpeak_retrieval=False, 
                prediction_config=None,
                retrieval_config=None,
                spec_to_mol_emb_weight: float = 1.0,
                spec_to_spec_emb_weight: float = 0.0,
                spec_to_spec_rule_weight: float = 0.0,
                spec_to_spec_rule_c_weight: float = 0.5,
            ):
    """
    对生成的SMILES列表进行重排序
    
    参数:
        smiles_list: SMILES字符串列表
        valid_mask: 有效性掩码列表，1表示有效
        query_spec: 原始光谱字符串
        formula: 目标分子式字符串
        use_valid_filter: 是否使用有效性过滤
        use_unique_filter: 是否使用唯一性过滤
        use_formula_filter: 是否使用分子式过滤
        use_cl_filter: 是否使用对比学习相似度
        use_sim_filter: 是否使用光谱相似度
        sim_weights: CL相似度权重，范围[0,1]，sim_filter权重为1-sim_weights
    
    返回:
        reranked_smiles_list: 重排序后的SMILES列表
    """
    smiles_list = db_mol.smiles_list
    mol_conf = db_mol.mol_conf_list

    n = len(smiles_list)

    # 1. 初始化valid_mask
    if not mol_conf and (use_valid_filter or use_nmrpeak_retrieval):
        mol_conf = get_molecules_conf(smiles_list)

    if use_valid_filter:
        valid_mask = [item['valid'] for item in mol_conf]
        valid_mask = np.array(valid_mask, dtype=bool)
    else:
        valid_mask = np.ones(n, dtype=bool)
    
    # 2. 唯一性过滤
    unique_mask = np.ones(n, dtype=bool)
    if use_unique_filter:
        seen_smiles = set()
        for i, smiles in enumerate(smiles_list):
            if valid_mask[i]:
                # 标准化SMILES以检测重复
                try:
                    mol = Chem.MolFromSmiles(smiles)
                    if mol is not None:
                        canonical_smiles = Chem.MolToSmiles(mol)
                        if canonical_smiles in seen_smiles:
                            unique_mask[i] = False
                        else:
                            seen_smiles.add(canonical_smiles)
                    else:
                        unique_mask[i] = False
                except:
                    unique_mask[i] = False
            else:
                unique_mask[i] = False
    
    # 3. 分子式过滤
    formula_mask = np.ones(n, dtype=bool)
    if use_formula_filter and formula is not None:
        target_formula = parse_molecular_formula_to_dict(formula)
        for i, smiles in enumerate(smiles_list):
            if valid_mask[i] and unique_mask[i]:
                try:
                    mol = Chem.MolFromSmiles(smiles)
                    if mol is not None:
                        mol_formula = Chem.rdMolDescriptors.CalcMolFormula(mol)
                        if parse_molecular_formula_to_dict(mol_formula) != target_formula:
                            formula_mask[i] = False
                    else:
                        formula_mask[i] = False
                except:
                    formula_mask[i] = False
            else:
                formula_mask[i] = False
    
    # 合并所有mask
    combined_mask = valid_mask & unique_mask & formula_mask
    
    # 4. 计算相似度得分
    if use_nmrpeak_retrieval:

        scores = np.zeros(n)

        # query_spec = SpectrumInput(spec_list=query_spec)  
        # db_mol = MoleculeInput(mol_conf_list=mol_conf)
        # db_spec = SpectrumInput(spec_list=sim_spec_list) 

        indices, scores = api_nmrpeak_retrieval(
            query_spec=query_spec,
            db_mol=db_mol,
            db_spec=db_spec,
            retrieval_type=RetrievalType.S2M,
            nmr_type=nmr_type,
            retrieval_config=retrieval_config,
            batch_size=batch_size,
            top_k=n,
            spec_to_mol_emb_weight = spec_to_mol_emb_weight,
            spec_to_spec_emb_weight = spec_to_spec_emb_weight,
            spec_to_spec_rule_weight = spec_to_spec_rule_weight,
            spec_to_spec_rule_c_weight = spec_to_spec_rule_c_weight,
        )
        ordered_indices = indices[0][np.argsort(indices[0])]
        scores = scores[0][np.argsort(indices[0])]
        scores = scores * combined_mask.astype(float)
    else:
        scores = combined_mask.astype(float)
    
    # 5. 排序
    sorted_indices = np.argsort(-scores)  # 降序排列
    sorted_scores = scores[sorted_indices]
    reranked_smiles_list = [smiles_list[i] for i in sorted_indices]
    return reranked_smiles_list, sorted_indices, sorted_scores

from nmrpeak.utils.transform_token import parse_generated_cnmr_peaks, parse_generated_hnmr_peaks
from nmrpeak.api.nmrpeak_retrieval import convert_mol_to_embedding, convert_spec_to_embedding
from nmrpeak.api.nmrpeak_retrieval import get_retrieval_config, api_nmrpeak_retrieval, RetrievalType, MoleculeInput, SpectrumInput
from nmrpeak.api.nmrpeak_prediction import api_nmrpeak_prediction
from itertools import islice
from tqdm import tqdm

import os
import pickle
from multiprocessing import Pool

def _init_worker(spec_list, query_spec_emb, model_result, model_result_conf, 
                 db_mol_emb, model_result_pred_seqs, db_spec_emb, config):
    """初始化工作进程，设置全局数据"""
    global _global_spec_list, _global_query_spec_emb, _global_model_result
    global _global_model_result_conf, _global_db_mol_emb, _global_model_result_pred_seqs
    global _global_db_spec_emb, _global_config
    
    _global_spec_list = spec_list
    _global_query_spec_emb = query_spec_emb
    _global_model_result = model_result
    _global_model_result_conf = model_result_conf
    _global_db_mol_emb = db_mol_emb
    _global_model_result_pred_seqs = model_result_pred_seqs
    _global_db_spec_emb = db_spec_emb
    _global_config = config


def rerank_single_item(index):
    """单个样本的重排序函数，使用全局共享数据"""
    # 从全局变量获取数据
    spec_list = _global_spec_list
    query_spec_emb = _global_query_spec_emb
    model_result = _global_model_result
    model_result_conf = _global_model_result_conf
    db_mol_emb = _global_db_mol_emb
    model_result_pred_seqs = _global_model_result_pred_seqs
    db_spec_emb = _global_db_spec_emb
    config = _global_config
    
    # Prepare query spectrum
    query_spec = spec_list[index:index+1]
    query_spec_embedding = query_spec_emb[index:index+1]
    query_spec = SpectrumInput(spec_list=query_spec, embedding=query_spec_embedding)
    
    # Prepare database molecules
    tmp_smiles_list = model_result[index]
    tmp_mol_conf = model_result_conf[index]
    db_mol_embedding = db_mol_emb[index]
    db_mol = MoleculeInput(smiles_list=tmp_smiles_list, mol_conf_list=tmp_mol_conf, embedding=db_mol_embedding)
    
    # Prepare database spectra
    sim_spec_list = model_result_pred_seqs[index]
    db_spec_embedding = db_spec_emb[index]
    db_spec = SpectrumInput(spec_list=sim_spec_list, embedding=db_spec_embedding) 

    # Get molecular formula if available
    formula = spec_list[index]['molecular_formula'] if 'molecular_formula' in spec_list[index] else None

    # Rerank
    reranked_smiles, sorted_indices, sorted_scores = rerank_gen(
                    query_spec=query_spec,
                    db_mol=db_mol,
                    db_spec=db_spec, 
                    formula=formula,
                    nmr_type=config['retrieval_nmr_type'],
                    batch_size=config['batch_size'],
                    use_valid_filter=config['use_valid_filter'], 
                    use_unique_filter=config['use_unique_filter'], 
                    use_formula_filter=config['use_formula_filter'], 
                    use_nmrpeak_retrieval=config['use_nmrpeak_retrieval'], 
                    prediction_config=config['prediction_config'],
                    retrieval_config=config['retrieval_config'],
                    spec_to_mol_emb_weight=config['spec_to_mol_emb_weight'],
                    spec_to_spec_emb_weight=config['spec_to_spec_emb_weight'],
                    spec_to_spec_rule_weight=config['spec_to_spec_rule_weight'],
                    spec_to_spec_rule_c_weight=config['spec_to_spec_rule_c_weight'],
    )
    
    return reranked_smiles, sorted_scores.tolist()



def api_nmrpeak_generation(
                        spec_list, 
                        nmr_type, 
                        generation_config=None, 
                        batch_size=64,
                        beam_size=10,
                        prediction_config=None, 
                        rerank=False, 
                        retrieval_config=None,
                        use_valid_filter=True,
                        use_unique_filter=False,
                        use_formula_filter=False,   
                        use_nmrpeak_retrieval=False,
                        spec_to_mol_emb_weight=1.0,
                        spec_to_spec_emb_weight=0.0,
                        spec_to_spec_rule_weight=0.0,
                        spec_to_spec_rule_c_weight=0.5,
                        model_result_cache_path=None,      
                        base_generation_cache_path=None,  
                        rerank_cache_path=None,           
                        ):
    """
    NMR peak generation with three-level caching support.
    
    Args:
        model_result_cache_path: Path to save/load final results. 
                                 - If rerank=False: saves base generation results
                                 - If rerank=True: saves reranked results
                                 If exists, load and return directly.
        
        base_generation_cache_path: Path to save/load base generation results (NEW!).
                                    This allows rerank=True to reuse base results from rerank=False.
                                    - If provided and exists: Load base generation, skip generation
                                    - If provided and not exists: Save base generation after creating
                                    - If None: Don't cache/load base generation separately
        
        rerank_cache_path: Path to save/load intermediate rerank data (predictions, embeddings).
                          Only used when rerank=True.
                          If exists, skip prediction and embedding computation.
    
    Cache Strategy:
        rerank=False:
            1. Check model_result_cache_path → return if exists
            2. Generate base results
            3. Save to model_result_cache_path (and base_generation_cache_path if provided)
        
        rerank=True:
            1. Check model_result_cache_path → return if exists (final reranked results)
            2. Check base_generation_cache_path → load if exists, skip generation
            3. If not cached, generate base results and save to base_generation_cache_path
            4. Check rerank_cache_path → load if exists, skip prediction/embedding
            5. If not cached, compute intermediate data and save to rerank_cache_path
            6. Perform reranking
            7. Save final results to model_result_cache_path
    """
    
    # Check if spec_list is provided
    if not spec_list:
        raise ValueError("Either spec_list must be provided.")
    
    # ==================== Check Final Result Cache ====================
    if model_result_cache_path and os.path.exists(model_result_cache_path):
        print(f"✓ Loading final results from cache: {model_result_cache_path}")
        with open(model_result_cache_path, 'rb') as f:
            cached_data = pickle.load(f)
        # Handle both tuple and single return formats
        if isinstance(cached_data, tuple):
            return cached_data
        else:
            return cached_data, None
    
    # ==================== Try Load Base Generation Results ====================
    model_result = None
    if base_generation_cache_path and os.path.exists(base_generation_cache_path):
        print(f"✓ Loading base generation results from cache: {base_generation_cache_path}")
        try:
            with open(base_generation_cache_path, 'rb') as f:
                cached_base = pickle.load(f)
            # Handle both tuple and single return formats
            if isinstance(cached_base, tuple):
                model_result = cached_base[0]
            else:
                model_result = cached_base
            print(f"  Loaded {len(model_result)} samples with {len(model_result[0])} candidates each")
        except Exception as e:
            print(f"✗ Failed to load base generation cache: {e}")
            print("  Will regenerate base results...")
            model_result = None
    
    # ==================== Generate Base Results if Not Cached ====================
    if model_result is None:
        print("Generating base molecular sequences...")
        args = generation_config[nmr_type]['args']
        args.batch_size = batch_size
        args.beam_size = beam_size
        task = generation_config[nmr_type]['task']
        model = generation_config[nmr_type]['model']

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        model = model.to(device)
        model.eval()
        
        # Call the single-model generation function
        pred_seqs = nmrpeak_generation(
            spec_list=spec_list,
            args=args,
            task=task,
            model=model
        )
        model = model.cpu()
        # Process generation results into model_result
        model_result = []
        for batch_index in range(len(pred_seqs)):
            for sample_index in range(len(pred_seqs[batch_index])):
                single_result = []
                for ret in pred_seqs[batch_index][sample_index]:
                    ret = "".join(ret)
                    single_result.append(ret)
                model_result.append(single_result)
        
        print(f"✓ Generation done. Generated {len(model_result)} samples with {len(model_result[0])} candidates each.")
        
        # Save base generation results if cache path provided
        if base_generation_cache_path:
            os.makedirs(os.path.dirname(base_generation_cache_path), exist_ok=True)
            print(f"✓ Saving base generation results to: {base_generation_cache_path}")
            with open(base_generation_cache_path, 'wb') as f:
                pickle.dump((model_result, None), f)
    
    # ==================== No Rerank: Save and Return ====================
    if not rerank:
        print("Reranking disabled. Returning base generation results.")
        result = (model_result, None)
        if model_result_cache_path:
            os.makedirs(os.path.dirname(model_result_cache_path), exist_ok=True)
            print(f"✓ Saving base results to cache: {model_result_cache_path}")
            with open(model_result_cache_path, 'wb') as f:
                pickle.dump(result, f)
        return result
    
    # ==================== Rerank Process ====================
    print("\n" + "="*60)
    print("Starting reranking process...")
    print("="*60)
    
    # Check if rerank intermediate cache exists
    rerank_data_loaded = False
    if rerank_cache_path and os.path.exists(rerank_cache_path):
        print(f"✓ Checking rerank intermediate cache: {rerank_cache_path}")
        try:
            with open(rerank_cache_path, 'rb') as f:
                cache_data = pickle.load(f)
            
            # Load all intermediate data
            cached_model_result = cache_data.get('model_result', [])
            flat_model_result_conf = cache_data['flat_model_result_conf']
            model_result_conf = cache_data['model_result_conf']
            model_result_pred_seqs = cache_data['model_result_pred_seqs']
            query_spec_emb = cache_data['query_spec_emb']
            db_mol_emb = cache_data['db_mol_emb']
            db_spec_emb = cache_data['db_spec_emb']
            retrieval_nmr_type = cache_data['retrieval_nmr_type']
            
            # Verify cache is compatible with current model_result
            if (len(cached_model_result) == len(model_result) and 
                len(cached_model_result[0]) == len(model_result[0])):
                rerank_data_loaded = True
                print(f"  ✓ Rerank intermediate data loaded successfully")
                print(f"  ✓ Skipping: molecular conformation, NMR prediction, embedding computation")
            else:
                print(f"  ✗ Cache size mismatch: cached={len(cached_model_result)}x{len(cached_model_result[0]) if cached_model_result else 0}, "
                      f"current={len(model_result)}x{len(model_result[0])}")
                print("  Will regenerate intermediate data...")
                rerank_data_loaded = False
        except Exception as e:
            print(f"✗ Failed to load rerank cache: {e}")
            print("  Will regenerate intermediate data...")
            rerank_data_loaded = False
    else:
        if rerank_cache_path:
            print(f"✗ Rerank cache not found: {rerank_cache_path}")
        print("  Will generate intermediate data...")
    
    # ==================== Generate Rerank Intermediate Data ====================
    if not rerank_data_loaded:
        print("\n" + "-"*60)
        print("Computing rerank intermediate data...")
        print("-"*60)
        
        # Get molecular conformations
        print("Step 1/4: Computing molecular conformations...")
        flat_model_result = [x for sub in model_result for x in sub]
        flat_model_result_conf = get_molecules_conf(flat_model_result)
        it = iter(flat_model_result_conf)
        model_result_conf = [list(islice(it, len(sub))) for sub in model_result]
        print(f"  ✓ Computed {len(flat_model_result_conf)} molecular conformations")
        
        # Predict NMR peaks for generated molecules
        print("Step 2/4: Predicting NMR peaks...")
        flat_model_result_pred_seqs_c = None
        flat_model_result_pred_seqs_h = None
        
        if nmr_type in ['C', 'CH', 'CF', 'CHF']:
            print("  - Predicting C-NMR peaks...")
            all_pred_seqs_c, all_pred_scores_c = api_nmrpeak_prediction(
                smiles_list=None, 
                mol_conf=flat_model_result_conf, 
                nmr_type='C', 
                prediction_config=prediction_config, 
                batch_size=batch_size,
                rerank=True, 
                retrieval_config=retrieval_config
            )
            flat_model_result_pred_seqs_c = [item[0] for item in all_pred_seqs_c]
            print(f"    ✓ Predicted {len(flat_model_result_pred_seqs_c)} C-NMR spectra")
                
        if nmr_type in ['H', 'HF', 'CH', 'CHF']:
            print("  - Predicting H-NMR peaks...")
            all_pred_seqs_h, all_pred_scores_h = api_nmrpeak_prediction(
                smiles_list=None, 
                mol_conf=flat_model_result_conf, 
                nmr_type='H', 
                prediction_config=prediction_config, 
                batch_size=batch_size,
                rerank=True, 
                retrieval_config=retrieval_config
            )
            flat_model_result_pred_seqs_h = [item[0] for item in all_pred_seqs_h]
            print(f"    ✓ Predicted {len(flat_model_result_pred_seqs_h)} H-NMR spectra")

        # Combine predictions based on NMR type
        if nmr_type in ['C', 'CF']:
            flat_model_result_pred_seqs = flat_model_result_pred_seqs_c
        elif nmr_type in ['H', 'HF']:
            flat_model_result_pred_seqs = flat_model_result_pred_seqs_h
        elif nmr_type in ['CH', 'CHF']:
            flat_model_result_pred_seqs = [
                flat_model_result_pred_seqs_c[i] | flat_model_result_pred_seqs_h[i] 
                for i in range(len(flat_model_result_pred_seqs_c))
            ]

        # Reshape to match model_result structure
        it = iter(flat_model_result_pred_seqs)
        model_result_pred_seqs = [list(islice(it, len(sub))) for sub in model_result]

        # Determine retrieval NMR type
        if nmr_type in ['C', 'CF']:
            retrieval_nmr_type = 'C'
        elif nmr_type in ['H', 'HF']:
            retrieval_nmr_type = 'H'
        elif nmr_type in ['CH', 'CHF']:
            retrieval_nmr_type = 'CH'
        
        # Compute embeddings
        print("Step 3/4: Computing embeddings...")
        print("  - Query spectra embeddings...")
        query_spec = SpectrumInput(spec_list=spec_list)
        query_spec_emb = convert_spec_to_embedding(query_spec, retrieval_nmr_type, retrieval_config)
        print(f"    ✓ Shape: {query_spec_emb.shape}")

        print("  - Generated molecules embeddings...")
        db_mol = MoleculeInput(mol_conf_list=flat_model_result_conf)
        db_mol_emb = convert_mol_to_embedding(db_mol, retrieval_nmr_type, retrieval_config).reshape(
            len(spec_list), -1, query_spec_emb.shape[-1]
        )
        print(f"    ✓ Shape: {db_mol_emb.shape}")

        print("  - Predicted spectra embeddings...")
        db_spec = SpectrumInput(spec_list=flat_model_result_pred_seqs) 
        db_spec_emb = convert_spec_to_embedding(db_spec, retrieval_nmr_type, retrieval_config).reshape(
            len(spec_list), -1, query_spec_emb.shape[-1]
        )
        print(f"    ✓ Shape: {db_spec_emb.shape}")
        
        # Save rerank intermediate data to cache
        print("Step 4/4: Saving intermediate data to cache...")
        if rerank_cache_path:
            os.makedirs(os.path.dirname(rerank_cache_path), exist_ok=True)
            cache_data = {
                'model_result': model_result,  # Save for validation
                'flat_model_result_conf': flat_model_result_conf,
                'model_result_conf': model_result_conf,
                'model_result_pred_seqs': model_result_pred_seqs,
                'query_spec_emb': query_spec_emb,
                'db_mol_emb': db_mol_emb,
                'db_spec_emb': db_spec_emb,
                'retrieval_nmr_type': retrieval_nmr_type,
            }
            with open(rerank_cache_path, 'wb') as f:
                pickle.dump(cache_data, f)
            print(f"  ✓ Saved to: {rerank_cache_path}")
        print("-"*60 + "\n")

    # ==================== Perform Reranking ====================
    print(f"Reranking {len(spec_list)} samples...")
    # model_result_rerank = []
    # model_score_rerank = []
    
    # for index in tqdm(range(len(spec_list)), total=len(spec_list), desc="Reranking"):
    #     # Prepare query spectrum
    #     query_spec = spec_list[index:index+1]
    #     query_spec_embedding = query_spec_emb[index:index+1]
    #     query_spec = SpectrumInput(spec_list=query_spec, embedding=query_spec_embedding)
        
    #     # Prepare database molecules
    #     tmp_smiles_list = model_result[index]
    #     tmp_mol_conf = model_result_conf[index]
    #     db_mol_embedding = db_mol_emb[index]
    #     db_mol = MoleculeInput(smiles_list=tmp_smiles_list, mol_conf_list=tmp_mol_conf, embedding=db_mol_embedding)
        
    #     # Prepare database spectra
    #     sim_spec_list = model_result_pred_seqs[index]
    #     db_spec_embedding = db_spec_emb[index]
    #     db_spec = SpectrumInput(spec_list=sim_spec_list, embedding=db_spec_embedding) 

    #     # Get molecular formula if available
    #     formula = spec_list[index]['molecular_formula'] if 'molecular_formula' in spec_list[index] else None

    #     # Rerank
    #     reranked_smiles, sorted_indices, sorted_scores = rerank_gen(
    #                     query_spec=query_spec,
    #                     db_mol=db_mol,
    #                     db_spec=db_spec, 
    #                     formula=formula,
    #                     nmr_type=retrieval_nmr_type,
    #                     use_valid_filter=use_valid_filter, 
    #                     use_unique_filter=use_unique_filter, 
    #                     use_formula_filter=use_formula_filter, 
    #                     use_nmrpeak_retrieval=use_nmrpeak_retrieval, 
    #                     prediction_config=prediction_config,
    #                     retrieval_config=retrieval_config,
    #                     spec_to_mol_emb_weight=spec_to_mol_emb_weight,
    #                     spec_to_spec_emb_weight=spec_to_spec_emb_weight,
    #                     spec_to_spec_rule_weight=spec_to_spec_rule_weight,
    #                     spec_to_spec_rule_c_weight=spec_to_spec_rule_c_weight,
    #     )

    #     model_result_rerank.append(reranked_smiles)
    #     model_score_rerank.append(sorted_scores.tolist())
    model_result_rerank = []
    model_score_rerank = []
    
    config = {
        'retrieval_nmr_type': retrieval_nmr_type,
        'use_valid_filter': use_valid_filter,
        'use_unique_filter': use_unique_filter,
        'use_formula_filter': use_formula_filter,
        'use_nmrpeak_retrieval': use_nmrpeak_retrieval,
        'prediction_config': prediction_config,
        'retrieval_config': retrieval_config,
        'spec_to_mol_emb_weight': spec_to_mol_emb_weight,
        'spec_to_spec_emb_weight': spec_to_spec_emb_weight,
        'spec_to_spec_rule_weight': spec_to_spec_rule_weight,
        'spec_to_spec_rule_c_weight': spec_to_spec_rule_c_weight,
        'batch_size': batch_size,
    }
    
    with Pool(
            initializer=_init_worker,
            initargs=(spec_list, query_spec_emb, model_result, model_result_conf,
                    db_mol_emb, model_result_pred_seqs, db_spec_emb, config)) as pool:
        results = list(tqdm(
            pool.imap(rerank_single_item, range(len(spec_list))),
            total=len(spec_list),
            desc="Reranking"
        ))
    
    for reranked_smiles, sorted_scores in results:
        model_result_rerank.append(reranked_smiles)
        model_score_rerank.append(sorted_scores)    
    print("✓ Reranking completed.")
    print("="*60 + "\n")
    
    # ==================== Save Final Results ====================
    result = (model_result_rerank, model_score_rerank)
    if model_result_cache_path:
        os.makedirs(os.path.dirname(model_result_cache_path), exist_ok=True)
        print(f"✓ Saving final reranked results to: {model_result_cache_path}")
        with open(model_result_cache_path, 'wb') as f:
            pickle.dump(result, f)
    
    return result
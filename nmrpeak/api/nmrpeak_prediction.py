from nmrpeak.utils.process_mol import smi2mol, mol2conf, get_molecules_conf
from nmrpeak.data import ListDataset, get_molecules_conf_dataset

import torch
import argparse
from nmrpeak.tasks.mol_trans_spec import MolTransSpecTask
from unicore import checkpoint_utils, distributed_utils, options, utils
from unicore.data import Dictionary
import numpy as np
import os
from pathlib import Path

def nmrpeak_prediction(mol_conf=None, nmr_type='H', args=None, task=None, model=None):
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

    # Perform prediction
    if nmr_type == 'C':
        max_len = 70
    elif nmr_type == 'H':
        max_len = 160

    pred_seqs_list = []
    for i, sample in enumerate(itr):
        sample = utils.move_to_cuda(sample) if use_cuda else sample
        pred_seqs, scores, targets = model.generate_(
            sample, 
            max_len=max_len, 
            beam_size=1, 
            temperature=1.0, 
            use_beam_search=False
        )
        pred_seqs_list.append(pred_seqs)
        print(f'Finished batch nmrpeak_prediction {i+1} / {len(itr)}', end='\r')
    return pred_seqs_list

def get_prediction_task(prediction_weight_paths, namespace_obj):

    # Set up the arguments from the provided namespace
    args = argparse.Namespace(**namespace_obj.__dict__)
    args.distributed_world_size = 1
    
    # Set up the task and model
    nmrtask = MolTransSpecTask.setup_task(args)
    models = []
    for prediction_weight_path in prediction_weight_paths:
        # Load pretrained model weights
        pretrain = torch.load(prediction_weight_path, weights_only = False)
        model_states = pretrain['model']
        
        model = nmrtask.build_model(args)
        model.load_state_dict(model_states, strict=True)
        
        # Setup device
        models.append(model)
    return args, nmrtask, models


def get_prediction_config(dict_path, nmr_type=None, base_dir=None, prediction_weight_dir=None):
    prediction_weight_paths_H_prefix = "/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/mol_trans_spec/si_0820/c0_h1_nh1_j1_t1_r1_f0_e0/lr3e-4_bs16_gpu8_unimol_pretrain1_frozen0_mol_trans_spec_bart_base_mol_trans_spec_60000_1000000"
    prediction_weight_paths_H = [
                                f'{prediction_weight_paths_H_prefix}/checkpoint_160_1000000.pt',
                                f'{prediction_weight_paths_H_prefix}/checkpoint_144_900000.pt',
                                f'{prediction_weight_paths_H_prefix}/checkpoint_128_800000.pt',
                                f'{prediction_weight_paths_H_prefix}/checkpoint_112_700000.pt',
                                f'{prediction_weight_paths_H_prefix}/checkpoint_96_600000.pt',
                                f'{prediction_weight_paths_H_prefix}/checkpoint_80_500000.pt',
                                f'{prediction_weight_paths_H_prefix}/checkpoint_64_400000.pt',
                                f'{prediction_weight_paths_H_prefix}/checkpoint_48_300000.pt',
                                f'{prediction_weight_paths_H_prefix}/checkpoint_40_250000.pt',
                                f'{prediction_weight_paths_H_prefix}/checkpoint_32_200000.pt',
                                ]
    prediction_namespace_obj_H = argparse.Namespace(no_progress_bar=False, log_interval=1000, log_format='simple', tensorboard_logdir='/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/mol_trans_spec/si_0820/c0_h1_nh1_j1_t1_r1_f0_e0/lr3e-4_bs16_gpu8_unimol_pretrain1_frozen0_mol_trans_spec_bart_base_mol_trans_spec_60000_1000000/tsb', wandb_project='', wandb_name='', seed=1, cpu=False, fp16=True, bf16=False, bf16_sr=False, allreduce_fp32_grad=False, fp16_no_flatten_grads=False, fp16_init_scale=4, fp16_scale_window=256, fp16_scale_tolerance=0.0, min_loss_scale=0.0001, threshold_loss_scale=None, user_dir='./unimol', empty_cache_freq=0, all_gather_list_size=16384, suppress_crashes=False, profile=False, ema_decay=-1.0, validate_with_ema=False, loss='mol_trans_spec', optimizer='adam', lr_scheduler='polynomial_decay', task='mol_trans_spec', num_workers=8, skip_invalid_size_inputs_valid_test=False, batch_size=16, required_batch_size_multiple=1, data_buffer_size=10, train_subset='train', valid_subset='valid', validate_interval=1, validate_interval_updates=10000, validate_after_updates=0, fixed_validation_seed=None, disable_validation=False, batch_size_valid=16, max_valid_steps=None, curriculum=0, distributed_world_size=8, distributed_rank=0, distributed_backend='nccl', distributed_init_method='env://', distributed_port=-1, device_id=0, distributed_no_spawn=True, ddp_backend='c10d', bucket_cap_mb=25, fix_batches_to_gpus=False, find_unused_parameters=False, fast_stat_sync=False, broadcast_buffers=False, nprocs_per_node=8, arch='mol_trans_spec_bart_base', max_epoch=0, max_update=1000000, stop_time_hours=0, clip_norm=1.0, per_sample_clip_norm=0, update_freq=[1], lr=[0.0003], stop_min_lr=-1, save_dir='/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/mol_trans_spec/si_0820/c0_h1_nh1_j1_t1_r1_f0_e0/lr3e-4_bs16_gpu8_unimol_pretrain1_frozen0_mol_trans_spec_bart_base_mol_trans_spec_60000_1000000', tmp_save_dir='./', restore_file='checkpoint_last.pt', finetune_from_model=None, load_from_ema=False, reset_dataloader=False, reset_lr_scheduler=False, reset_meters=False, reset_optimizer=False, optimizer_overrides='{}', save_interval=1, save_interval_updates=10000, keep_interval_updates=100, keep_last_epochs=1, keep_best_checkpoints=-1, no_save=False, no_epoch_checkpoints=True, no_last_checkpoints=False, no_save_optimizer_state=False, best_checkpoint_metric='token_acc', maximize_best_checkpoint_metric=True, patience=-1, checkpoint_suffix='', unimol_pretrained_path='/fs_mol/fjxu/Spectra/NMR/NMRNet_results/saved/mol_pre_all_h_220816.pt', freeze_unimol=False, data='/fs_mol/fjxu/proj_data/Spectra/NMR/si_0820/lmdb_dataset', task_name=None, no_shuffle=False, dict_name='dict.txt', max_seq_len=512, max_atoms=512, use_cnmr=False, use_hnmr=True, use_h_nh=True, use_h_jvalue=True, use_h_category=True, use_range_shift=True, use_formula=False, use_spec_end_token=False, adam_betas='(0.9, 0.99)', adam_eps=1e-06, weight_decay=0.0, force_anneal=None, warmup_updates=60000, warmup_ratio=-1.0, end_learning_rate=0.0, power=1.0, total_num_update=1000000, no_seed_provided=False)
    prediction_namespace_obj_H.dict_path = dict_path

    prediction_weight_paths_C_prefix = "/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/mol_trans_spec/si_0820/c1_h0_nh0_j0_t0_r0_f0_e0/lr3e-4_bs16_gpu8_unimol_pretrain1_frozen0_mol_trans_spec_bart_base_mol_trans_spec_60000_1000000"
    prediction_weight_paths_C = [
                                f'{prediction_weight_paths_C_prefix}/checkpoint_164_1000000.pt',
                                f'{prediction_weight_paths_C_prefix}/checkpoint_147_900000.pt',
                                f'{prediction_weight_paths_C_prefix}/checkpoint_131_800000.pt',
                                f'{prediction_weight_paths_C_prefix}/checkpoint_115_700000.pt',
                                f'{prediction_weight_paths_C_prefix}/checkpoint_98_600000.pt',
                                f'{prediction_weight_paths_C_prefix}/checkpoint_82_500000.pt',
                                f'{prediction_weight_paths_C_prefix}/checkpoint_66_400000.pt',
                                f'{prediction_weight_paths_C_prefix}/checkpoint_49_300000.pt',
                                f'{prediction_weight_paths_C_prefix}/checkpoint_41_250000.pt',
                                f'{prediction_weight_paths_C_prefix}/checkpoint_33_200000.pt',
                                ]
    prediction_namespace_obj_C = argparse.Namespace(no_progress_bar=False, log_interval=1000, log_format='simple', tensorboard_logdir='/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/mol_trans_spec/si_0820/c1_h0_nh0_j0_t0_r0_f0_e0/lr3e-4_bs16_gpu8_unimol_pretrain1_frozen0_mol_trans_spec_bart_base_mol_trans_spec_60000_1000000/tsb', wandb_project='', wandb_name='', seed=1, cpu=False, fp16=True, bf16=False, bf16_sr=False, allreduce_fp32_grad=False, fp16_no_flatten_grads=False, fp16_init_scale=4, fp16_scale_window=256, fp16_scale_tolerance=0.0, min_loss_scale=0.0001, threshold_loss_scale=None, user_dir='./unimol', empty_cache_freq=0, all_gather_list_size=16384, suppress_crashes=False, profile=False, ema_decay=-1.0, validate_with_ema=False, loss='mol_trans_spec', optimizer='adam', lr_scheduler='polynomial_decay', task='mol_trans_spec', num_workers=8, skip_invalid_size_inputs_valid_test=False, batch_size=16, required_batch_size_multiple=1, data_buffer_size=10, train_subset='train', valid_subset='valid', validate_interval=1, validate_interval_updates=10000, validate_after_updates=0, fixed_validation_seed=None, disable_validation=False, batch_size_valid=16, max_valid_steps=None, curriculum=0, distributed_world_size=8, distributed_rank=0, distributed_backend='nccl', distributed_init_method='env://', distributed_port=-1, device_id=0, distributed_no_spawn=True, ddp_backend='c10d', bucket_cap_mb=25, fix_batches_to_gpus=False, find_unused_parameters=False, fast_stat_sync=False, broadcast_buffers=False, nprocs_per_node=8, arch='mol_trans_spec_bart_base', max_epoch=0, max_update=1000000, stop_time_hours=0, clip_norm=1.0, per_sample_clip_norm=0, update_freq=[1], lr=[0.0003], stop_min_lr=-1, save_dir='/fs_mol/fjxu/Spectra/NMR/Uni-Mol/unimol/results/mol_trans_spec/si_0820/c1_h0_nh0_j0_t0_r0_f0_e0/lr3e-4_bs16_gpu8_unimol_pretrain1_frozen0_mol_trans_spec_bart_base_mol_trans_spec_60000_1000000', tmp_save_dir='./', restore_file='checkpoint_last.pt', finetune_from_model=None, load_from_ema=False, reset_dataloader=False, reset_lr_scheduler=False, reset_meters=False, reset_optimizer=False, optimizer_overrides='{}', save_interval=1, save_interval_updates=10000, keep_interval_updates=100, keep_last_epochs=1, keep_best_checkpoints=-1, no_save=False, no_epoch_checkpoints=True, no_last_checkpoints=False, no_save_optimizer_state=False, best_checkpoint_metric='token_acc', maximize_best_checkpoint_metric=True, patience=-1, checkpoint_suffix='', unimol_pretrained_path='/fs_mol/fjxu/Spectra/NMR/NMRNet_results/saved/mol_pre_all_h_220816.pt', freeze_unimol=False, data='/fs_mol/fjxu/proj_data/Spectra/NMR/si_0820/lmdb_dataset', task_name=None, no_shuffle=False, dict_name='dict.txt', max_seq_len=512, max_atoms=512, use_cnmr=True, use_hnmr=False, use_h_nh=False, use_h_jvalue=False, use_h_category=False, use_range_shift=False, use_formula=False, use_spec_end_token=False, adam_betas='(0.9, 0.99)', adam_eps=1e-06, weight_decay=0.0, force_anneal=None, warmup_updates=60000, warmup_ratio=-1.0, end_learning_rate=0.0, power=1.0, total_num_update=1000000, no_seed_provided=False)
    prediction_namespace_obj_C.dict_path = dict_path

    prediction_config = {
        'H': {
            'prediction_weight_paths': prediction_weight_paths_H,
            'namespace_obj': prediction_namespace_obj_H  
        },
        'C': {
            'prediction_weight_paths': prediction_weight_paths_C,
            'namespace_obj': prediction_namespace_obj_C  
        }
    }

    if nmr_type:
        prediction_config = {nmr_type: prediction_config[nmr_type]}

    for nmr_type in prediction_config.keys():
        if prediction_weight_dir:
            path_dir = Path(base_dir) / 'prediction' / 'all_weights' / prediction_weight_dir / nmr_type
            pt_paths = list(path_dir.glob('**/*.pt'))
            prediction_config[nmr_type]['prediction_weight_paths'] = pt_paths

        prediction_weight_paths = prediction_config[nmr_type]['prediction_weight_paths']
        namespace_obj = prediction_config[nmr_type]['namespace_obj']
        
        args, task, models = get_prediction_task(prediction_weight_paths, namespace_obj)
        
        # Add args, task, and models to the prediction_config
        prediction_config[nmr_type]['args'] = args
        prediction_config[nmr_type]['task'] = task
        prediction_config[nmr_type]['models'] = models
    
    return prediction_config

from nmrpeak.utils.transform_token import parse_generated_cnmr_peaks, parse_generated_hnmr_peaks
from nmrpeak.api.nmrpeak_retrieval import get_retrieval_config, api_nmrpeak_retrieval, RetrievalType, MoleculeInput, SpectrumInput
from nmrpeak.api.nmrpeak_retrieval import convert_mol_to_embedding, convert_spec_to_embedding

from multiprocessing import Pool
from functools import partial

def init_worker(mol_conf, total_model_result, nmr_type, retrieval_config, num_models_to_use):
    """初始化每个工作进程"""
    global _global_data
    _global_data = {
        'mol_conf': mol_conf,
        'total_model_result': total_model_result,
        'nmr_type': nmr_type,
        'retrieval_config': retrieval_config,
        'num_models_to_use': num_models_to_use
    }

def process_single_item(i):
    """处理单个项目的函数 - 简化版"""
    data = _global_data
    
    mol_conf_list = data['mol_conf'][i:i+1]
    spec_list = data['total_model_result'][i]
    query_mol = MoleculeInput(mol_conf_list=mol_conf_list)
    db_spec = SpectrumInput(spec_list=spec_list) 

    indices, scores = api_nmrpeak_retrieval(
        query_mol=query_mol,
        db_spec=db_spec,
        retrieval_type=RetrievalType.M2S,
        nmr_type=data['nmr_type'],
        retrieval_config=data['retrieval_config'],
        top_k=data['num_models_to_use'],
    )
    
    sorted_spec_list = [spec_list[idx] for idx in indices[0]]
    return sorted_spec_list, scores[0].tolist()

# 使用多进程池加速
def parallel_rerank(mol_conf, total_model_result, nmr_type, retrieval_config, num_models_to_use):
    """并行化的重排序函数"""
    
    with Pool(
        initializer=init_worker,
        initargs=(mol_conf, total_model_result, nmr_type, retrieval_config, num_models_to_use)
    ) as pool:
        results = pool.map(process_single_item, range(len(total_model_result)))
    
    # 分离结果
    total_model_result_rerank = [r[0] for r in results]
    total_model_score_rerank = [r[1] for r in results]
    
    return total_model_result_rerank, total_model_score_rerank



def api_nmrpeak_prediction(smiles_list, mol_conf, nmr_type, prediction_config, batch_size=64, rerank=False, retrieval_config=None, max_models=10):
    # Check if either smiles_list or mol_conf is provided
    if not (smiles_list or mol_conf):
        raise ValueError("Either smiles_list or mol_conf must be provided.")
    
    # Prepare molecule configuration
    if smiles_list:
        mol_conf = get_molecules_conf(smiles_list)

    # Ensure that the number of models does not exceed the maximum allowed
    args = prediction_config[nmr_type]['args']
    args.batch_size = batch_size
    task = prediction_config[nmr_type]['task']
    models = prediction_config[nmr_type]['models']
    num_models_to_use = min(max_models, len(models))
    models = models[:num_models_to_use]

    # Store the results for each model
    all_pred_seqs = []
    
    # Loop through all model paths for multi-model prediction
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for model in models:
        model = model.to(device)
        model.eval()
        # Call the single-model prediction function
        pred_seqs = nmrpeak_prediction(
            mol_conf=mol_conf,
            nmr_type=nmr_type,
            args=args,
            task=task,
            model=model
        )
        model = model.cpu()
        # Assuming predict_nmr_spectra returns predictions and scores
        # For simplicity, we will assume pred_seqs contains the sequence and scores is a list of prediction scores
        all_pred_seqs.append(pred_seqs)
    total_model_result = []
    for models_index in range(len(all_pred_seqs)):
        single_model_result = []
        for batch_index in range(len(all_pred_seqs[models_index])):
            for sample_index in range(len(all_pred_seqs[models_index][batch_index])):
                if nmr_type == 'C':
                    ret = parse_generated_cnmr_peaks(all_pred_seqs[models_index][batch_index][sample_index])
                    ret = {'c_nmr_peaks': ret}
                elif nmr_type == 'H':
                    ret = parse_generated_hnmr_peaks(all_pred_seqs[models_index][batch_index][sample_index])
                    ret = {'h_nmr_peaks': ret}
                single_model_result.append(ret)
        total_model_result.append(single_model_result)
    
    total_model_result = list(map(list, zip(*total_model_result)))
    print("Prediction done. Use M2S retrieval to rerank the predicted spectra.")
    flat_model_result = [subitem for item in (total_model_result) for subitem in item]


    # # If rerank is enabled, combine predictions and rerank them
    if rerank:
        query_mol = MoleculeInput(mol_conf_list=mol_conf)
        db_spec = SpectrumInput(spec_list=flat_model_result) 

        query_emb = convert_mol_to_embedding(query_mol, nmr_type, retrieval_config)
        db_spec_emb = convert_spec_to_embedding(db_spec, nmr_type, retrieval_config).reshape(len(mol_conf), num_models_to_use, -1)

        total_model_result_rerank = []
        total_model_score_rerank = []
        for i in range(len(total_model_result)):
            mol_embedding = query_emb[i:i+1]
            spec_list = total_model_result[i]
            spec_embedding = db_spec_emb[i]
            query_mol = MoleculeInput(embedding=mol_embedding)
            db_spec = SpectrumInput(embedding=spec_embedding) 

            indices, scores = api_nmrpeak_retrieval(
                query_mol=query_mol,
                db_spec=db_spec,
                retrieval_type=RetrievalType.M2S,
                nmr_type=nmr_type,
                retrieval_config=retrieval_config,
                batch_size=args.batch_size,
                top_k=num_models_to_use,
            )
            sorted_spec_list = [spec_list[idx] for idx in indices[0]]
            total_model_result_rerank.append(sorted_spec_list)
            total_model_score_rerank.append(scores[0].tolist())

        # total_model_result_rerank, total_model_score_rerank = parallel_rerank(
        #     mol_conf, 
        #     total_model_result, 
        #     nmr_type, 
        #     retrieval_config, 
        #     num_models_to_use,
        # )
        return total_model_result_rerank, total_model_score_rerank
    #     # Flatten the predictions and scores
    #     flattened_preds = [item for sublist in all_pred_seqs for item in sublist]
    #     flattened_scores = [item for sublist in all_scores for item in sublist]
        
    #     # Sort based on scores (higher scores first), assuming higher score means better prediction
    #     reranked_preds = [x for _, x in sorted(zip(flattened_scores, flattened_preds), reverse=True)]
        
    #     return reranked_preds
    else:
    #     # If no rerank, return the predictions from all models
        return total_model_result, None

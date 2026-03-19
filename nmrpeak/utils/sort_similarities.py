
import numpy as np
from tqdm import tqdm
from multiprocessing import Pool
import os

def batch_sort(similarities, top_k, batch_size=1000, use_multiprocess=False):
    num_samples = similarities.shape[0]
    
    if use_multiprocess:
        return _batch_sort_multiprocess(similarities, top_k, batch_size)
    else:
        return _batch_sort_single_process(similarities, top_k, batch_size)

def _batch_sort_single_process(similarities, top_k, batch_size):
    """单进程版本"""
    num_samples = similarities.shape[0]
    all_indices = []
    
    for start_idx in tqdm(range(0, num_samples, batch_size), 
                         desc="sorting batches (single process)", 
                         total=(num_samples + batch_size - 1) // batch_size):
        end_idx = min(start_idx + batch_size, num_samples)
        batch_similarities = similarities[start_idx:end_idx]
        batch_indices = np.argsort(-batch_similarities, axis=1)[:, :top_k]
        all_indices.append(batch_indices)
    
    return np.vstack(all_indices)

def _process_batch(args):
    """处理单个批次的函数，用于多进程"""
    start_idx, batch_similarities, top_k = args
    batch_indices = np.argsort(-batch_similarities, axis=1)[:, :top_k]
    return batch_indices

def _batch_sort_multiprocess(similarities, top_k, batch_size):
    """多进程版本"""
    num_samples = similarities.shape[0]
    
    # 准备批次数据
    batch_args = []
    for start_idx in range(0, num_samples, batch_size):
        end_idx = min(start_idx + batch_size, num_samples)
        batch_similarities = similarities[start_idx:end_idx]
        batch_args.append((start_idx, batch_similarities, top_k))
    
    # 使用多进程处理
    num_processes = min(os.cpu_count(), len(batch_args))
    
    with Pool(processes=num_processes) as pool:
        results = list(tqdm(pool.imap(_process_batch, batch_args), 
                          total=len(batch_args),
                          desc="sorting batches (multiprocess)"))
    
    return np.vstack(results)

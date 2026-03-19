import os
import pickle
import argparse
import numpy as np
from pathlib import Path
from nmrpeak.api.nmrpeak_prediction import api_nmrpeak_prediction, get_prediction_config
from nmrpeak.api.nmrpeak_retrieval import (
    get_retrieval_config, 
    api_nmrpeak_retrieval, 
    RetrievalType, 
    MoleculeInput, 
    SpectrumInput
)
from nmrpeak.data import LMDBDataset, NormNmrDataset
from nmrpeak.utils.smiles_hit_metrics import evaluate_smiles_hit, print_evaluation_results
from nmrpeak.utils.sort_similarities import batch_sort

import os

def get_memory_info_os_gb():
    try:
        with open('/proc/meminfo', 'r') as f:
            lines = f.readlines()
            
        mem_info = {}
        for line in lines:
            if 'MemTotal:' in line:
                mem_info['total'] = int(line.split()[1]) / (1024 * 1024)  # GB
            elif 'MemAvailable:' in line:
                mem_info['available'] = int(line.split()[1]) / (1024 * 1024)  # GB
            elif 'MemFree:' in line:
                mem_info['free'] = int(line.split()[1]) / (1024 * 1024)  # GB
        
        if 'total' in mem_info and 'available' in mem_info:
            mem_info['used'] = mem_info['total'] - mem_info['available']
            mem_info['percent'] = (mem_info['used'] / mem_info['total']) * 100
            
        print("=" * 50)
        print("System Memory Information (GB):")
        print(f"Total Memory: {mem_info.get('total', 0):.3f} GB")
        print(f"Used Memory: {mem_info.get('used', 0):.3f} GB")
        print(f"Available Memory: {mem_info.get('available', 0):.3f} GB")
        print(f"Free Memory: {mem_info.get('free', 0):.3f} GB")
        print(f"Memory Usage: {mem_info.get('percent', 0):.1f}%")
        print("=" * 50)

        return mem_info
    except Exception as e:
        print(f"Unable to read memory information: {e}")
        return {}

def parse_args():
    parser = argparse.ArgumentParser(description='NMR Retrieval with Cache Management')
    
    # Dataset configuration
    parser.add_argument('--results_dir', type=str, help='Base directory for results')
    parser.add_argument('--weights_dir', type=str, help='Base directory for model weights')
    parser.add_argument('--data_dir', type=str, help='Base path for dataset storage')
    parser.add_argument('--dict_path', type=str, help='Path to dictionary file for tokenization')
    parser.add_argument('--prediction_weight_dir', type=str, default='default', help='Directory name for prediction weight configuration')
    parser.add_argument('--retrieval_weight_dir', type=str, default='default', help='Directory name for retrieval weight configuration')
    parser.add_argument('--dataset_name', type=str, default='si_0820',
                        help='Dataset name')
    parser.add_argument('--split', type=str, default='test',
                        help='Split to LMDB dataset')
    
    # NMR type
    parser.add_argument('--nmr_type', type=str, default='CH', 
                        choices=['C', 'H', 'CH'],
                        help='NMR type')
    
    # Retrieval parameters
    parser.add_argument('--use_formula_filter', action='store_true', default=False,
                        help='Use formula filter')
    
    # Weight parameters
    parser.add_argument('--spec_to_mol_emb_weight', type=float, default=0.0,
                        help='Spec to mol embedding weight')
    parser.add_argument('--spec_to_spec_emb_weight', type=float, default=0.0,
                        help='Spec to spec embedding weight')
    parser.add_argument('--spec_to_spec_rule_weight', type=float, default=0.0,
                        help='Spec to spec rule weight')
    parser.add_argument('--spec_to_spec_rule_c_weight', type=float, default=0.0,
                        help='Spec to spec rule C weight')
    
    # Evaluation parameters
    parser.add_argument('--k_list', type=int, nargs='+', default=[1, 3, 5, 10, 20, 50, 100, 1000, 5000, 10000],
                        help='K list for evaluation')
    parser.add_argument('--eval_size', type=int, default=10,
                        help='Beam size for evaluation')
    parser.add_argument('--batch_size', type=int, default=16,
                        help='Batch size for evaluation')
    
    # Cache control
    parser.add_argument('--force_regenerate', action='store_true', default=False,
                        help='Force regenerate even if cache exists')
    
    # Combined scores
    parser.add_argument('--use_combined_scores', action='store_true', default=False,
                        help='Use combined scores from different methods')
    parser.add_argument('--use_multiprocess', action='store_true', default=False,
                        help='Use multiprocessing for retrieval')
    
    return parser.parse_args()


def generate_result_path(base_dir, dataset_name, split, eval_size, nmr_type, prediction_weight_dir, retrieval_weight_dir, use_formula_filter,
                        spec_to_mol_emb_weight, spec_to_spec_emb_weight,
                        spec_to_spec_rule_weight, spec_to_spec_rule_c_weight):
    """Generate result directory path based on parameters"""
    
    # Create subdirectory name from parameters
    params_str = (f"ff{int(use_formula_filter)}_"
                  f"m{spec_to_mol_emb_weight:.1f}_se{spec_to_spec_emb_weight:.1f}_"
                  f"sr{spec_to_spec_rule_weight:.1f}_sc{spec_to_spec_rule_c_weight:.1f}")
    
    result_dir = Path(base_dir) / f'{dataset_name}_{split}_{eval_size}_pck_{prediction_weight_dir}_rck_{retrieval_weight_dir}' / nmr_type / params_str
    shared_dir = Path(base_dir) / f'{dataset_name}_{split}_{eval_size}_pck_{prediction_weight_dir}_rck_{retrieval_weight_dir}' / nmr_type / 'shared'
    
    return result_dir, shared_dir


def calculate_recall_from_original(indices, top_ks=[1, 5, 10]):
    """Calculate recall metrics for retrieval results"""
    n_samples = indices.shape[0]
    
    recalls = {}
    
    for k in top_ks:
        correct_count = 0
        wrong_samples = []
        
        for i in range(n_samples):
            if i in indices[i, :k]:
                correct_count += 1
            else:
                wrong_samples.append(i)
        
        recall = correct_count / n_samples
        recalls[f'top_{k}'] = {
            'recall': recall,
            'correct_count': correct_count,
            'wrong_count': len(wrong_samples),
            'wrong_samples': wrong_samples
        }
    
    return recalls


def main():
    args = parse_args()
    args.k_list = [k for k in args.k_list if k <= args.eval_size]
    
    # Generate result paths
    result_dir, shared_dir = generate_result_path(
        f'{args.results_dir}/retrieval', args.dataset_name, args.split, args.eval_size, args.nmr_type, args.prediction_weight_dir, args.retrieval_weight_dir, args.use_formula_filter,
        args.spec_to_mol_emb_weight, args.spec_to_spec_emb_weight,
        args.spec_to_spec_rule_weight, args.spec_to_spec_rule_c_weight
    )
    
    # Create directories if not exist
    result_dir.mkdir(parents=True, exist_ok=True)
    shared_dir.mkdir(parents=True, exist_ok=True)
    print(f"Results will be saved to: {result_dir}")
    print(f"Shared files will be saved to: {shared_dir}")
    
    # Define file paths
    m2s_result_path = shared_dir / 'm2s_retrieval_result.pkl'
    pred_specs_path = shared_dir / 'predicted_spectra.pkl'
    s2m_result_path = result_dir / 's2m_retrieval_result.pkl'
    final_metrics_path = result_dir / 'final_metrics.pkl'
    log_path = result_dir / 'retrieval.log'
    
    # Initialize configurations
    print("Loading configurations...")
    retrieval_config = get_retrieval_config(dict_path=args.dict_path, base_dir=args.weights_dir, retrieval_weight_dir=args.retrieval_weight_dir)
    
    # Load dataset
    lmdb_path = f'{args.data_dir}/{args.dataset_name}/lmdb_dataset/{args.split}.lmdb'
    print(f"Loading dataset from {lmdb_path}...")
    lmdbdataset = LMDBDataset(lmdb_path)
    dataset = NormNmrDataset(
        lmdbdataset, 
        use_cnmr=(args.nmr_type in ['C', 'CH', 'CF', 'CHF']), 
        use_hnmr=(args.nmr_type in ['H', 'CH', 'HF', 'CHF'])
    )
    
    sample = len(dataset)
    print(f"Dataset loaded: {sample} samples")
    
    # Prepare data
    print("Preparing data...")
    spec_list = []
    conf_list = []
    smiles_list = []
    formula_list = []
    for i in range(sample):
        spec_list.append(dataset[i])
        smiles_list.append(dataset[i]['smiles_canonical'])
        formula_list.append(dataset[i]['molecular_formula'])
        ret = {'atoms': dataset[i]['atoms'], 'coordinates': dataset[i]['coordinates']}
        conf_list.append(ret)
    
    # ==================== M2S Retrieval (Baseline) ====================
    print("\n" + "="*60)
    print("STEP 1: Molecule-to-Spectrum (M2S) Retrieval")
    print("="*60)
    
    if m2s_result_path.exists() and not args.force_regenerate:
        print(f"Loading M2S results from cache: {m2s_result_path}")
        with open(m2s_result_path, 'rb') as f:
            m2s_cache = pickle.load(f)
            m2s_indices = m2s_cache['indices']
            m2s_scores = m2s_cache['scores']
    else:
        print("Running M2S retrieval...")
        query_mol = MoleculeInput(mol_conf_list=conf_list)
        db_spec = SpectrumInput(spec_list=spec_list)
        
        m2s_indices, m2s_scores = api_nmrpeak_retrieval(
            query_mol=query_mol,
            db_spec=db_spec,
            retrieval_type=RetrievalType.M2S,
            nmr_type=args.nmr_type,
            retrieval_config=retrieval_config,
            batch_size=args.batch_size,
            top_k=len(spec_list),
            use_multiprocess=args.use_multiprocess
        )
        
        # Save M2S results
        print(f"Saving M2S results to: {m2s_result_path}")
        with open(m2s_result_path, 'wb') as f:
            pickle.dump({'indices': m2s_indices, 'scores': m2s_scores}, f)
    # Calculate M2S recall
    m2s_recalls = calculate_recall_from_original(m2s_indices, top_ks=args.k_list)
    del m2s_indices, m2s_scores  
    
    # ==================== Spectrum Prediction ====================
    if not args.use_combined_scores:
        print("\n" + "="*60)
        print("STEP 2: Predicting NMR Spectra")
        print("="*60)
        
        if args.spec_to_spec_emb_weight == 0.0 and args.spec_to_spec_rule_weight == 0.0:
            model_result_pred_seqs = None
        elif pred_specs_path.exists() and not args.force_regenerate:
            print(f"Loading predicted spectra from cache: {pred_specs_path}")
            with open(pred_specs_path, 'rb') as f:
                model_result_pred_seqs = pickle.load(f)
        else:
            print("Predicting spectra for molecules...")
            prediction_config = get_prediction_config(dict_path=args.dict_path, base_dir=args.weights_dir, prediction_weight_dir=args.prediction_weight_dir)
            
            model_result_pred_seqs_c = None
            model_result_pred_seqs_h = None
            
            if args.nmr_type in ['C', 'CH', 'CF', 'CHF']:
                print("  - Predicting C-NMR peaks...")
                all_pred_seqs_c, all_pred_scores_c = api_nmrpeak_prediction(
                    smiles_list=None, 
                    mol_conf=conf_list, 
                    nmr_type='C', 
                    prediction_config=prediction_config, 
                    batch_size=args.batch_size,
                    rerank=True, 
                    retrieval_config=retrieval_config
                )
                model_result_pred_seqs_c = [item[0] for item in all_pred_seqs_c]
                print(f"    ✓ Predicted {len(model_result_pred_seqs_c)} C-NMR spectra")
            
            if args.nmr_type in ['H', 'HF', 'CH', 'CHF']:
                print("  - Predicting H-NMR peaks...")
                all_pred_seqs_h, all_pred_scores_h = api_nmrpeak_prediction(
                    smiles_list=None, 
                    mol_conf=conf_list, 
                    nmr_type='H', 
                    prediction_config=prediction_config, 
                    batch_size=args.batch_size,
                    rerank=True, 
                    retrieval_config=retrieval_config
                )
                model_result_pred_seqs_h = [item[0] for item in all_pred_seqs_h]
                print(f"    ✓ Predicted {len(model_result_pred_seqs_h)} H-NMR spectra")
            
            # Combine predictions based on NMR type
            if args.nmr_type in ['C', 'CF']:
                model_result_pred_seqs = model_result_pred_seqs_c
            elif args.nmr_type in ['H', 'HF']:
                model_result_pred_seqs = model_result_pred_seqs_h
            elif args.nmr_type in ['CH', 'CHF']:
                model_result_pred_seqs = [
                    model_result_pred_seqs_c[i] | model_result_pred_seqs_h[i] 
                    for i in range(len(model_result_pred_seqs_c))
                ]
            
            # Save predicted spectra
            print(f"Saving predicted spectra to: {pred_specs_path}")
            with open(pred_specs_path, 'wb') as f:
                pickle.dump(model_result_pred_seqs, f)
    else:
        print("\n" + "="*60)
        print("Skipping STEP 2: Spectrum Prediction (use_combined_scores enabled)")
        print("="*60)
    
    # ==================== S2M Retrieval ====================
    print("\n" + "="*60)
    print("STEP 3: Spectrum-to-Molecule (S2M) Retrieval")
    print("="*60)
    
    if args.use_combined_scores:
        print("Combining results from cache with weights set to specified parameters...")
        
        # Define paths for cached results
        base_dir = result_dir.parent
        mol_path = base_dir / f"ff{int(args.use_formula_filter)}_m1.0_se0.0_sr0.0_sc0.0/s2m_retrieval_result.pkl"
        spec_path = base_dir / f"ff{int(args.use_formula_filter)}_m0.0_se1.0_sr0.0_sc0.0/s2m_retrieval_result.pkl"
        rule_c1_path = base_dir / f"ff{int(args.use_formula_filter)}_m0.0_se0.0_sr1.0_sc1.0/s2m_retrieval_result.pkl"
        rule_c0_path = base_dir / f"ff{int(args.use_formula_filter)}_m0.0_se0.0_sr1.0_sc0.0/s2m_retrieval_result.pkl"
        print("mem 0")
        get_memory_info_os_gb()

        # Load cached results
        if mol_path.exists():
            with open(mol_path, 'rb') as f:
                mol_cache = pickle.load(f)
                indices_mol = mol_cache['indices']
                scores_mol = mol_cache['scores']
        else:
            print(f"Warning: File not found - {mol_path}")
            mol_cache = None
            indices_mol = None
            scores_mol = None
        restored_scores_mol = np.zeros_like(scores_mol) if scores_mol is not None else None
        if scores_mol is not None:
            for i, (indices, scores) in enumerate(zip(indices_mol, scores_mol)):
                restored_scores_mol[i, indices] = scores
        print("mem 1")
        get_memory_info_os_gb()
        del scores_mol, indices_mol, mol_cache
        get_memory_info_os_gb()

        if spec_path.exists():
            with open(spec_path, 'rb') as f:
                spec_cache = pickle.load(f)
                indices_spec = spec_cache['indices']
                scores_spec = spec_cache['scores']
        else:
            print(f"Warning: File not found - {spec_path}")
            spec_cache = None
            indices_spec = None
            scores_spec = None
        restored_scores_spec = np.zeros_like(scores_spec) if scores_spec is not None else None
        if scores_spec is not None:
            for i, (indices, scores) in enumerate(zip(indices_spec, scores_spec)):
                restored_scores_spec[i, indices] = scores
        print("mem 2")
        get_memory_info_os_gb()
        del scores_spec, indices_spec, spec_cache
        get_memory_info_os_gb()

        if rule_c1_path.exists():
            with open(rule_c1_path, 'rb') as f:
                rule_c1_cache = pickle.load(f)
                indices_rule_c1 = rule_c1_cache['indices']
                scores_rule_c1 = rule_c1_cache['scores']
        else:
            print(f"Warning: File not found - {rule_c1_path}")
            rule_c1_cache = None
            indices_rule_c1 = None
            scores_rule_c1 = None
        restored_scores_rule_c1 = np.zeros_like(scores_rule_c1) if scores_rule_c1 is not None else None
        if scores_rule_c1 is not None:
            for i, (indices, scores) in enumerate(zip(indices_rule_c1, scores_rule_c1)):
                restored_scores_rule_c1[i, indices] = scores
        print("mem 3")
        get_memory_info_os_gb()
        del scores_rule_c1, indices_rule_c1, rule_c1_cache
        get_memory_info_os_gb()

        if rule_c0_path.exists():
            with open(rule_c0_path, 'rb') as f:
                rule_c0_cache = pickle.load(f)
                indices_rule_c0 = rule_c0_cache['indices']
                scores_rule_c0 = rule_c0_cache['scores']
        else:
            print(f"Warning: File not found - {rule_c0_path}")
            rule_c0_cache = None
            indices_rule_c0 = None
            scores_rule_c0 = None
        restored_scores_rule_c0 = np.zeros_like(scores_rule_c0) if scores_rule_c0 is not None else None
        if scores_rule_c0 is not None:
            for i, (indices, scores) in enumerate(zip(indices_rule_c0, scores_rule_c0)):
                restored_scores_rule_c0[i, indices] = scores
        print("mem 4")
        get_memory_info_os_gb()
        del scores_rule_c0, indices_rule_c0, rule_c0_cache
        get_memory_info_os_gb()
        
        # Combine scores based on NMR type
        if args.nmr_type in ['CH', 'CHF']:
            combined_scores = (
                args.spec_to_mol_emb_weight * restored_scores_mol +
                args.spec_to_spec_emb_weight * restored_scores_spec +
                args.spec_to_spec_rule_weight * (
                    args.spec_to_spec_rule_c_weight * restored_scores_rule_c1 +
                    (1 - args.spec_to_spec_rule_c_weight) * restored_scores_rule_c0
                )
            )
            del restored_scores_rule_c1
        else:
            combined_scores = (
                args.spec_to_mol_emb_weight * restored_scores_mol +
                args.spec_to_spec_emb_weight * restored_scores_spec +
                args.spec_to_spec_rule_weight * restored_scores_rule_c0
            )
        print("mem 5")
        get_memory_info_os_gb()
        del restored_scores_mol, restored_scores_spec, restored_scores_rule_c0
        get_memory_info_os_gb()
        s2m_indices = batch_sort(combined_scores, len(spec_list), use_multiprocess=args.use_multiprocess)
        s2m_scores = np.take_along_axis(combined_scores, s2m_indices, axis=1)

    else:
        if s2m_result_path.exists() and not args.force_regenerate:
            print(f"Loading S2M results from cache: {s2m_result_path}")
            with open(s2m_result_path, 'rb') as f:
                s2m_cache = pickle.load(f)
                s2m_indices = s2m_cache['indices']
                s2m_scores = s2m_cache['scores']
        else:
            print("Running S2M retrieval...")
            query_spec = SpectrumInput(spec_list=spec_list)
            db_mol = MoleculeInput(mol_conf_list=conf_list)
            db_spec = SpectrumInput(spec_list=model_result_pred_seqs)
            
            if args.use_formula_filter:
                query_formulas = formula_list
                db_formulas = formula_list
            else:
                query_formulas = None
                db_formulas = None
            
            s2m_indices, s2m_scores = api_nmrpeak_retrieval(
                query_spec=query_spec,
                db_mol=db_mol,
                db_spec=db_spec,
                retrieval_type=RetrievalType.S2M,
                nmr_type=args.nmr_type,
                retrieval_config=retrieval_config,
                batch_size=args.batch_size,
                query_formulas=query_formulas,
                db_formulas=db_formulas,
                spec_to_mol_emb_weight=args.spec_to_mol_emb_weight,
                spec_to_spec_emb_weight=args.spec_to_spec_emb_weight,
                spec_to_spec_rule_weight=args.spec_to_spec_rule_weight,
                spec_to_spec_rule_c_weight=args.spec_to_spec_rule_c_weight,
                top_k=len(spec_list),
                use_multiprocess=args.use_multiprocess
            )
            
            # Save S2M results
            print(f"Saving S2M results to: {s2m_result_path}")
            with open(s2m_result_path, 'wb') as f:
                pickle.dump({'indices': s2m_indices, 'scores': s2m_scores}, f)
    print("mem 6")
    get_memory_info_os_gb()
    del s2m_scores
    get_memory_info_os_gb()

    # Calculate S2M recall
    s2m_recalls = calculate_recall_from_original(s2m_indices, top_ks=args.k_list)
    
    # ==================== Final Evaluation ====================
    print("\n" + "="*60)
    print("STEP 4: Final SMILES-based Evaluation")
    print("="*60)
    
    pred_smiles_list = [
        smiles_list[idx] 
        for sample_indices in s2m_indices 
        for idx in sample_indices[:args.eval_size]
    ]
    
    targets = smiles_list
    predictions = pred_smiles_list
    
    metrics = evaluate_smiles_hit(
        target_smiles=targets,
        predict_smiles=predictions,
        k_list=args.k_list,
        beam_size=args.eval_size,
    )
    
    # Save final metrics

    print(f"Saving final metrics to: {final_metrics_path}")
    with open(final_metrics_path, 'wb') as f:
        pickle.dump(metrics, f)
    
    # ==================== Print and Log Results ====================
    import sys
    
    class Tee:
        def __init__(self, *files):
            self.files = files
        
        def write(self, obj):
            for f in self.files:
                f.write(obj)
                f.flush()
        
        def flush(self):
            for f in self.files:
                f.flush()
    
    # Open log file and redirect output
    log_file = open(log_path, "w", encoding="utf-8")
    original_stdout = sys.stdout
    sys.stdout = Tee(original_stdout, log_file)
    
    print("\n" + "="*80)
    print("RETRIEVAL EVALUATION RESULTS")
    print("="*80)
    
    # Print M2S results
    print("\n>>> M2S (Molecule-to-Spectrum) Retrieval Results:")
    print("-" * 80)
    for k, result in m2s_recalls.items():
        print(f"{k}: {result['recall']:.4f} ({result['correct_count']}/{sample})")
    
    # Print S2M results
    print("\n>>> S2M (Spectrum-to-Molecule) Retrieval Results:")
    print("-" * 80)
    for k, result in s2m_recalls.items():
        print(f"{k}: {result['recall']:.4f} ({result['correct_count']}/{sample})")
    
    # Print final SMILES-based evaluation
    print("\n>>> Final SMILES-based Evaluation:")
    print("-" * 80)
    print_evaluation_results(metrics, args.k_list)
    
    print("="*80)
    print(f"\nAll results saved to: {result_dir}")
    print(f"Shared files saved to: {shared_dir}")
    print("="*80)
    
    # Restore stdout and close log file
    sys.stdout = original_stdout
    log_file.close()


if __name__ == '__main__':
    get_memory_info_os_gb()
    main()
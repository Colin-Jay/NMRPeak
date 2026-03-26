import os
import pickle
import argparse
from pathlib import Path
from nmrpeak.api.nmrpeak_prediction import get_prediction_config
from nmrpeak.api.nmrpeak_retrieval import get_retrieval_config
from nmrpeak.api.nmrpeak_generation import get_generation_config, api_nmrpeak_generation
from nmrpeak.data import LMDBDataset, NormNmrDataset
from nmrpeak.utils.smiles_hit_metrics import evaluate_smiles_hit, print_evaluation_results

def parse_args():
    parser = argparse.ArgumentParser(description='NMR Generation with Cache Management')
    
    # Dataset configuration
    parser.add_argument('--results_dir', type=str, help='Base directory for results')
    parser.add_argument('--weights_dir', type=str, help='Base directory for model weights')
    parser.add_argument('--data_dir', type=str, help='Base path for dataset storage')
    parser.add_argument('--dict_path', type=str, help='Path to dictionary file for tokenization')
    parser.add_argument('--prediction_weight_dir', type=str, default='default', help='Directory name for prediction weight configuration')
    parser.add_argument('--retrieval_weight_dir', type=str, default='default', help='Directory name for retrieval weight configuration')
    parser.add_argument('--generation_weight_dir', type=str, default='default', help='Directory name for generation weight configuration')
    parser.add_argument('--dataset_name', type=str, default='si_0820',
                        help='Dataset name')
    parser.add_argument('--split', type=str, 
                        default='test',
                        help='Split to LMDB dataset')
    
    # NMR type
    parser.add_argument('--nmr_type', type=str, default='C', choices=['C', 'H', 'CH', 'CF', 'HF', 'CHF'],
                        help='NMR type')
    
    # Generation parameters
    parser.add_argument('--rerank', action='store_true', default=False,
                        help='Enable reranking')
    parser.add_argument('--use_valid_filter', action='store_true', default=False,
                        help='Use valid filter')
    parser.add_argument('--use_unique_filter', action='store_true', default=False,
                        help='Use unique filter')
    parser.add_argument('--use_formula_filter', action='store_true', default=False,
                        help='Use formula filter')
    parser.add_argument('--use_nmrpeak_retrieval', action='store_true', default=False,
                        help='Use NMR peak retrieval')
    
    # Weight parameters
    parser.add_argument('--spec_to_mol_emb_weight', type=float, default=0.0,
                        help='Spec to mol embedding weight')
    parser.add_argument('--spec_to_spec_emb_weight', type=float, default=0.0,
                        help='Spec to spec embedding weight')
    parser.add_argument('--spec_to_spec_rule_weight', type=float, default=0.0,
                        help='Spec to spec rule weight')
    parser.add_argument('--spec_to_spec_rule_c_weight', type=float, default=0.5,
                        help='Spec to spec rule C weight')
    
    # Evaluation parameters
    parser.add_argument('--k_list', type=int, nargs='+', default=[1, 3, 5, 10, 20, 50, 100, 1000, 5000, 10000],
                        help='K list for evaluation')
    parser.add_argument('--beam_size', type=int, default=10,
                        help='Beam size for evaluation')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size for evaluation')
    parser.add_argument('--eval_flag', action='store_true', default=False,
                        help='Whether to perform evaluation')
    
    # Cache control
    parser.add_argument('--force_regenerate', action='store_true', default=False,
                        help='Force regenerate even if cache exists')
    parser.add_argument('--skip_rerank_cache', action='store_true', default=False,
                        help='Skip using rerank cache')
    
    return parser.parse_args()

def generate_result_path(base_dir, dataset_name, split, beam_size, nmr_type, prediction_weight_dir, retrieval_weight_dir, generation_weight_dir, rerank, use_valid_filter, 
                        use_unique_filter, use_formula_filter, use_nmrpeak_retrieval,
                        spec_to_mol_emb_weight, spec_to_spec_emb_weight,
                        spec_to_spec_rule_weight, spec_to_spec_rule_c_weight):
    """Generate result directory path based on parameters"""
    
    # Create subdirectory name from parameters
    params_str = (f"rr{int(rerank)}_vf{int(use_valid_filter)}_uf{int(use_unique_filter)}_"
                  f"ret{int(use_nmrpeak_retrieval)}_ff{int(use_formula_filter)}_"
                  f"m{spec_to_mol_emb_weight:.1f}_se{spec_to_spec_emb_weight:.1f}_"
                  f"sr{spec_to_spec_rule_weight:.1f}_sc{spec_to_spec_rule_c_weight:.1f}")
    
    result_dir = Path(base_dir) / f'{dataset_name}_{split}_{beam_size}_pck_{prediction_weight_dir}_rck_{retrieval_weight_dir}' / f'gck_{generation_weight_dir}' / nmr_type / params_str
    base_dir = Path(base_dir) / f'{dataset_name}_{split}_{beam_size}_pck_{prediction_weight_dir}_rck_{retrieval_weight_dir}' / f'gck_{generation_weight_dir}' / nmr_type 

    return result_dir, base_dir


def main():
    args = parse_args()
    args.k_list = [k for k in args.k_list if k <= args.beam_size]
    # Generate result path
    result_dir, base_dir = generate_result_path(
        f'{args.results_dir}/generation', args.dataset_name, args.split, args.beam_size, args.nmr_type, args.prediction_weight_dir, args.retrieval_weight_dir, args.generation_weight_dir, args.rerank, args.use_valid_filter, 
        args.use_unique_filter, args.use_formula_filter, args.use_nmrpeak_retrieval,
        args.spec_to_mol_emb_weight, args.spec_to_spec_emb_weight,
        args.spec_to_spec_rule_weight, args.spec_to_spec_rule_c_weight
    )
    
    # Create directory if not exists
    result_dir.mkdir(parents=True, exist_ok=True)
    print(f"Results will be saved to: {result_dir}")
    
    # Define file paths
    base_dir_path = base_dir /  'base_model_result.pkl'
    rerank_cache_path = base_dir / 'rerank_cache.pkl' if args.rerank else None
    model_result_path = result_dir / 'model_result.pkl'
    metrics_path = result_dir / 'metrics.pkl'
    
    # Initialize configurations
    print("Loading configurations...")
    prediction_config = get_prediction_config(dict_path=args.dict_path, base_dir=args.weights_dir, prediction_weight_dir=args.prediction_weight_dir)
    retrieval_config = get_retrieval_config(dict_path=args.dict_path, base_dir=args.weights_dir, retrieval_weight_dir=args.retrieval_weight_dir)
    generation_config = get_generation_config(dict_path=args.dict_path, nmr_type=args.nmr_type, base_dir=args.weights_dir, generation_weight_dir=args.generation_weight_dir)
    
    # Load dataset
    lmdb_path = f'{args.data_dir}/{args.dataset_name}/lmdb_dataset/{args.split}.lmdb'
    print(f"Loading dataset from {lmdb_path}...")
    lmdbdataset = LMDBDataset(lmdb_path)
    dataset = NormNmrDataset(lmdbdataset, 
                            use_cnmr=(args.nmr_type in ['C', 'CH', 'CF', 'CHF']), 
                            use_hnmr=(args.nmr_type in ['H', 'CH', 'HF', 'CHF']))
    
    sample = len(dataset)
    print(f"Dataset loaded: {sample} samples")
    
    # Prepare data
    print("Preparing data...")
    spec_list = []
    smiles_list = []
    for i in range(sample):
        spec_list.append(dataset[i])
        smiles_list.append(dataset[i]['smiles_canonical'])

    # ==================== Model Generation with Cache ====================
    print("="*60)
    print(f"Final result cache: {model_result_path}")
    print(f"  Exists: {model_result_path.exists()}")
    if args.rerank:
        print(f"Rerank cache: {rerank_cache_path}")
        print(f"  Exists: {rerank_cache_path.exists()}")
    print(f"Force regenerate: {args.force_regenerate}")
    print(f"Skip rerank cache: {args.skip_rerank_cache}")
    print("="*60 + "\n")
    
    # Prepare cache paths based on args
    gen_cache_path = None if args.force_regenerate else model_result_path
    rerank_cache = None if (args.skip_rerank_cache or not args.rerank) else rerank_cache_path
    
    model_result, model_scores = api_nmrpeak_generation(
        spec_list=spec_list, 
        nmr_type=args.nmr_type, 
        generation_config=generation_config, 
        batch_size=args.batch_size,
        beam_size=args.beam_size,
        prediction_config=prediction_config, 
        rerank=args.rerank, 
        retrieval_config=retrieval_config, 
        use_valid_filter=args.use_valid_filter, 
        use_unique_filter=args.use_unique_filter, 
        use_formula_filter=args.use_formula_filter, 
        use_nmrpeak_retrieval=args.use_nmrpeak_retrieval, 
        spec_to_mol_emb_weight=args.spec_to_mol_emb_weight, 
        spec_to_spec_emb_weight=args.spec_to_spec_emb_weight, 
        spec_to_spec_rule_weight=args.spec_to_spec_rule_weight, 
        spec_to_spec_rule_c_weight=args.spec_to_spec_rule_c_weight,
        model_result_cache_path=gen_cache_path,
        base_generation_cache_path=base_dir_path,  
        rerank_cache_path=rerank_cache,   
    )
    
    # ==================== Evaluation ====================
    if not args.eval_flag:
        print("Evaluation flag not set. Skipping evaluation.")
        return
    reranked_smiles_list = model_result
    reranked_smiles_list = [x for sub in reranked_smiles_list for x in sub]
    targets = smiles_list
    predictions = reranked_smiles_list
    
    metrics = evaluate_smiles_hit(
        target_smiles=targets,
        predict_smiles=predictions,
        k_list=args.k_list,
        beam_size=args.beam_size,
    )
    
    # Save metrics
    print(f"Saving metrics to {metrics_path}")
    with open(metrics_path, 'wb') as f:
        pickle.dump(metrics, f)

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

    # Print results
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    log_path = result_dir / 'metrics.log'
    log_file = open(log_path, "w", encoding="utf-8")
    original_stdout = sys.stdout
    sys.stdout = Tee(original_stdout, log_file)

    print_evaluation_results(metrics, args.k_list)

    sys.stdout = original_stdout
    log_file.close()
    print("="*50)
    print(f"\nAll results saved to: {result_dir}")

if __name__ == '__main__':
    main()
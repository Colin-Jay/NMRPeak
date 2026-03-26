import os
import pickle
import argparse
from pathlib import Path
from nmrpeak.api.nmrpeak_prediction import get_prediction_config, api_nmrpeak_prediction
from nmrpeak.api.nmrpeak_retrieval import get_retrieval_config
from nmrpeak.data import LMDBDataset, NormNmrDataset
from nmrpeak.utils.spectrum_similarity_scorer import CNMRSimilarityScorer, HNMRSimilarityScorer
from nmrpeak.utils.transform_token import convert_peaks_list

def parse_args():
    parser = argparse.ArgumentParser(description='NMR Prediction with Cache Management')
    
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
    parser.add_argument('--nmr_type', type=str, default='C', choices=['C', 'H'],
                        help='NMR type')
    parser.add_argument('--batch_size', type=int, default=64,
                        help='Batch size for prediction')
    parser.add_argument('--max_models', type=int, default=10,
                        help='Maximum number of models to use for prediction')
    
    # Prediction parameters
    parser.add_argument('--rerank', action='store_true', default=False,
                        help='Enable reranking')
    parser.add_argument('--eval_flag', action='store_true', default=False,
                        help='Whether to perform evaluation')
    # Cache control
    parser.add_argument('--force_regenerate', action='store_true', default=False,
                        help='Force regenerate even if cache exists')
    
    return parser.parse_args()

def generate_result_path(base_dir, dataset_name, split, nmr_type, prediction_weight_dir, retrieval_weight_dir, rerank, max_models):
    """Generate result directory path based on parameters"""
    
    # Create subdirectory name from parameters
    params_str = f"mm{max_models}_rr{int(rerank)}"
    
    result_dir = Path(base_dir) / f'{dataset_name}_{split}_pck_{prediction_weight_dir}_rck_{retrieval_weight_dir}' / nmr_type / params_str
    
    return result_dir

def calculate_similarity_metrics(spec_list, pred_results, nmr_type):
    """Calculate similarity metrics between predicted and ground truth spectra"""
    if nmr_type == 'C':
        scorer = CNMRSimilarityScorer()
        peak_key = 'c_nmr_peaks'
    elif nmr_type == 'H':
        scorer = HNMRSimilarityScorer()
        peak_key = 'h_nmr_peaks'
    else:
        raise ValueError(f"Unsupported NMR type: {nmr_type}")
    
    metrics = []
    for i in range(len(spec_list)):
        if nmr_type == 'C':
            gt_spectrum = [item['delta (ppm)'] for item in spec_list[i][peak_key]]
            pred_spectrum = [item['delta (ppm)'] for item in pred_results[i][0][peak_key]]
        elif nmr_type == 'H':    
            gt_spectrum = convert_peaks_list([item for item in spec_list[i][peak_key]])
            pred_spectrum = convert_peaks_list([item for item in pred_results[i][0][peak_key]])
        # Calculate similarity
        result = scorer.calculate_similarity_score(gt_spectrum, pred_spectrum)
        
        metrics.append(result)
    
    return metrics

def main():
    args = parse_args()
    
    # Generate result path
    result_dir = generate_result_path(
        f'{args.results_dir}/prediction', args.dataset_name, args.split, args.nmr_type, args.prediction_weight_dir, args.retrieval_weight_dir, args.rerank, args.max_models
    )
    
    # Create directory if not exists
    result_dir.mkdir(parents=True, exist_ok=True)
    print(f"Results will be saved to: {result_dir}")
    
    # Define file paths
    pred_result_path = result_dir / 'prediction_result.pkl'
    metrics_path = result_dir / 'metrics.pkl'
    
    # Initialize configurations
    print("Loading configurations...")
    prediction_config = get_prediction_config(dict_path=args.dict_path, nmr_type=args.nmr_type, base_dir=args.weights_dir, prediction_weight_dir=args.prediction_weight_dir)
    retrieval_config = get_retrieval_config(dict_path=args.dict_path, base_dir=args.weights_dir, retrieval_weight_dir=args.retrieval_weight_dir)
    
    # Load dataset
    lmdb_path = f'{args.data_dir}/{args.dataset_name}/lmdb_dataset/{args.split}.lmdb'
    print(f"Loading dataset from {lmdb_path}...")
    lmdbdataset = LMDBDataset(lmdb_path)
    if args.eval_flag:
        dataset = NormNmrDataset(lmdbdataset, 
                                use_cnmr=(args.nmr_type == 'C'), 
                                use_hnmr=(args.nmr_type == 'H'))
    else:
        dataset = lmdbdataset
    
    sample = len(dataset)
    print(f"Dataset loaded: {sample} samples")
    
    # Prepare data
    print("Preparing data...")
    spec_list = []
    conf_list = []
    for i in range(sample):
        spec_list.append(dataset[i])
        ret = {
            'atoms': dataset[i]['atoms'], 
            'coordinates': dataset[i]['coordinates']
        }
        conf_list.append(ret)
    
    # ==================== Model Prediction ====================
    print("="*60)
    print(f"Prediction result cache: {pred_result_path}")
    print(f"  Exists: {pred_result_path.exists()}")
    print(f"Force regenerate: {args.force_regenerate}")
    print("="*60 + "\n")
    
    if pred_result_path.exists() and not args.force_regenerate:
        print(f"Loading cached prediction results from {pred_result_path}")
        with open(pred_result_path, 'rb') as f:
            cache_data = pickle.load(f)
            all_pred_seqs = cache_data['pred_seqs']
            all_pred_scores = cache_data['pred_scores']
    else:
        print("Running prediction...")
        all_pred_seqs, all_pred_scores = api_nmrpeak_prediction(
            smiles_list=None,
            mol_conf=conf_list,
            nmr_type=args.nmr_type,
            prediction_config=prediction_config,
            batch_size=args.batch_size,
            rerank=args.rerank,
            retrieval_config=retrieval_config,
            max_models=args.max_models,
        )
        
        # Save prediction results
        print(f"Saving prediction results to {pred_result_path}")
        with open(pred_result_path, 'wb') as f:
            pickle.dump({
                'pred_seqs': all_pred_seqs,
                'pred_scores': all_pred_scores
            }, f)
    
    # ==================== Evaluation ====================
    if not args.eval_flag:
        print("Evaluation flag not set. Skipping evaluation.")
        return
    print("\nCalculating similarity metrics...")
    metrics = calculate_similarity_metrics(spec_list, all_pred_seqs, args.nmr_type)
    
    # Calculate average similarity
    avg_similarity = sum(m['similarity'] for m in metrics) / len(metrics)
    avg_n_delta_peak = sum(m['n_delta_peak'] for m in metrics) / len(metrics)
    # Save metrics
    print(f"Saving metrics to {metrics_path}")
    total_metrics = {
        'all_metrics': metrics,
        'avg_similarity': avg_similarity,
        'avg_n_delta_peak': avg_n_delta_peak
    }

    with open(metrics_path, 'wb') as f:
        pickle.dump(total_metrics, f)
    
    # Print results
    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(f"NMR Type: {args.nmr_type}")
    print(f"Rerank: {args.rerank}")
    print(f"Average Similarity: {avg_similarity:.4f}")
    print(f"Average Number of Delta Peaks: {avg_n_delta_peak:.2f}")

    print("="*50)
    print(f"\nAll results saved to: {result_dir}")

if __name__ == '__main__':
    main()
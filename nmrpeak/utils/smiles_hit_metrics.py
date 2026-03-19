import os
import math
from typing import List, Dict, Tuple
from collections import defaultdict
from multiprocessing import Pool
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
import warnings
warnings.filterwarnings('ignore')

def canonical_smiles(smiles: str) -> str:
    """Convert SMILES to canonical form."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return smiles
        return Chem.MolToSmiles(mol, canonical=True)
    except:
        return smiles

def canonical_smiles_noisomer(smiles: str) -> str:
    """Convert SMILES to canonical form."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return smiles
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
    except:
        return smiles


def is_valid_smiles(smiles: str) -> bool:
    """Check if SMILES is valid."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        return mol is not None
    except:
        return False

def calculate_similarity(smiles1: str, smiles2: str) -> float:
    """Calculate Tanimoto similarity between two SMILES."""
    try:
        mol1 = Chem.MolFromSmiles(smiles1)
        mol2 = Chem.MolFromSmiles(smiles2)
        if mol1 is None or mol2 is None:
            return 0.0
        
        fp1 = AllChem.GetMorganFingerprintAsBitVect(mol1, 2, nBits=1024)
        fp2 = AllChem.GetMorganFingerprintAsBitVect(mol2, 2, nBits=1024)
        
        return DataStructs.TanimotoSimilarity(fp1, fp2)
    except:
        return 0.0

def process_batch(args) -> Dict[str, List[Dict]]:
    """Process a batch of SMILES pairs."""
    batch_targets, batch_predictions, k_list = args
    batch_results = defaultdict(list)
    
    for i, (target, preds) in enumerate(zip(batch_targets, batch_predictions)):
        # Get canonical target SMILES
        target_canon = canonical_smiles(target)
        target_canon_noisomer = canonical_smiles_noisomer(target)
        if target_canon is None:
            print(target)
            # Skip invalid target SMILES
            continue
            
        # Process all beam predictions
        beam_results = {
            'valid': [],
            'canonical': [],
            'canonical_noisomer': [],
            'similarities': []
        }
        
        for pred in preds:
            # Check validity
            is_valid = is_valid_smiles(pred)
            beam_results['valid'].append(is_valid)
            
            # Get canonical form if valid
            if is_valid:
                canon_pred = canonical_smiles(pred)
                beam_results['canonical'].append(canon_pred)

                canon_pred_noisomer = canonical_smiles_noisomer(pred)
                beam_results['canonical_noisomer'].append(canon_pred_noisomer) 

                # Calculate similarity
                similarity = calculate_similarity(target_canon, canon_pred)
                beam_results['similarities'].append(similarity)
            else:
                beam_results['canonical'].append(None)
                beam_results['canonical_noisomer'].append(None)
                beam_results['similarities'].append(0.0)
        
        # Store results for different k values
        for k in k_list:
            k_valid = sum(beam_results['valid'][:k])
            k_canonical = beam_results['canonical'][:k]
            k_canonical_noisomer = beam_results['canonical_noisomer'][:k]
            k_similarities = beam_results['similarities'][:k]
            
            # Calculate recall (target in top-k)
            recall_hit = target_canon in [c for c in k_canonical if c is not None]
            recall_hit_noisomer = target_canon_noisomer in [c for c in k_canonical_noisomer if c is not None]
            
            # Calculate uniqueness
            unique_canonical = set(c for c in k_canonical if c is not None)
            uniqueness = len(unique_canonical)
            
            # Max similarity
            max_similarity = max(k_similarities) if k_similarities else 0.0
            
            batch_results[f'k_{k}'].append({
                'recall_hit': recall_hit,
                'recall_hit_noisomer': recall_hit_noisomer,
                'valid_count': k_valid,
                'total_count': k,
                'unique_count': uniqueness,
                'max_similarity': max_similarity
            })
    
    return dict(batch_results)

def evaluate_smiles_hit(
    target_smiles: List[str],
    predict_smiles: List[str],
    k_list: List[int],
    beam_size: int,
    # num_processes: int = 4,
    batch_size: int = 100
) -> Dict[str, Dict[str, float]]:
    """
    Evaluate SMILES hit results.
    
    Args:
        target_smiles: List of target SMILES
        predict_smiles: List of predicted SMILES (length = len(target_smiles) * beam_size)
        k_list: List of k values to evaluate
        beam_size: Beam search size
        num_processes: Number of processes for parallel processing
        batch_size: Batch size for processing
    
    Returns:
        Dictionary containing evaluation metrics for each k value
    """
    # Validate inputs
    if len(predict_smiles) != len(target_smiles) * beam_size:
        raise ValueError(f"predict_smiles length ({len(predict_smiles)}) must equal "
                       f"target_smiles length ({len(target_smiles)}) × beam_size ({beam_size})")
    
    if any(k > beam_size for k in k_list):
        raise ValueError(f"All k values must be <= beam_size ({beam_size})")
    
    # Reshape predictions into beams
    predictions_reshaped = []
    for i in range(len(target_smiles)):
        start_idx = i * beam_size
        end_idx = start_idx + beam_size
        predictions_reshaped.append(predict_smiles[start_idx:end_idx])
    
    # Create batches for parallel processing
    batches = []
    for i in range(0, len(target_smiles), batch_size):
        end_idx = min(i + batch_size, len(target_smiles))
        batch_targets = target_smiles[i:end_idx]
        batch_predictions = predictions_reshaped[i:end_idx]
        batches.append((batch_targets, batch_predictions, k_list))
    
    # Process batches in parallel
    all_results = defaultdict(list)
    
    with Pool() as pool:
        for batch_result in pool.imap(process_batch, batches):
            for k, results in batch_result.items():
                all_results[k].extend(results)
    
    # Calculate final metrics
    final_metrics = {}
    
    for k in k_list:
        k_str = f'k_{k}'
        if k_str not in all_results:
            continue
            
        results = all_results[k_str]
        n_samples = len(results)
        if n_samples == 0:
            final_metrics[f'top_{k}'] = {
                'recall': 0.0,
                'validity': 0.0,
                'uniqueness': 0.0,
                'max_similarity': 0.0,
                'n_samples': 0,
                'recall_hits': 0,
                'recall_hits_noisomer': 0,
                'total_valid': 0,
                'total_molecules': 0,
                'total_unique': 0
            }
            continue
        
        # Calculate metrics
        recall_hits = sum(r['recall_hit'] for r in results)
        recall_hits_noisomer = sum(r['recall_hit_noisomer'] for r in results)
        total_valid = sum(r['valid_count'] for r in results)
        total_molecules = sum(r['total_count'] for r in results)
        total_unique = sum(r['unique_count'] for r in results)
        max_similarities = [r['max_similarity'] for r in results]
        
        final_metrics[f'top_{k}'] = {
            'recall': recall_hits / n_samples,
            'recall_noisomer': recall_hits_noisomer / n_samples,
            'validity': total_valid / total_molecules,
            'uniqueness': total_unique / total_valid,
            'max_similarity': np.mean(max_similarities),
            'n_samples': n_samples,
            'recall_hits': recall_hits,
            'recall_hits_noisomer': recall_hits_noisomer,
            'total_valid': total_valid,
            'total_molecules': total_molecules,
            'total_unique': total_unique
        }
    
    return final_metrics

def print_evaluation_results(metrics: Dict[str, Dict[str, float]], k_list: List[int]):
    """Print evaluation results in a formatted table."""
    print("\n" + "="*80)
    print("SMILES Evaluation Results")
    print("="*80)
    
    header = f"{'Metric':<20} {'Top-K':<10} {'Value':<10} {'Count':<10} {'Details'}"
    print(header)
    print("-"*80)
    
    for k in k_list:
        k_key = f'top_{k}'
        if k_key not in metrics:
            continue
            
        m = metrics[k_key]
        
        # Recall
        print(f"{'Recall':<20} {k:<10} {m['recall']:.4f}{'':<6} "
              f"{m['recall_hits']}/{m['n_samples']}")

        # Recall No Isomer
        print(f"{'Recall No Isomer':<20} {k:<10} {m['recall_noisomer']:.4f}{'':<6} "
              f"{m['recall_hits_noisomer']}/{m['n_samples']}")
        
        # Validity
        print(f"{'Validity':<20} {k:<10} {m['validity']:.4f}{'':<6} "
              f"{m['total_valid']}/{m['total_molecules']}")
        
        # Uniqueness
        print(f"{'Uniqueness':<20} {k:<10} {m['uniqueness']:.4f}{'':<6} "
              f"{m['total_unique']}/{m['total_valid']}")
        
        # Max Similarity
        print(f"{'Max Similarity':<20} {k:<10} {m['max_similarity']:.4f}{'':<6} "
              f"Mean of {m['n_samples']} samples")
        
        if k != k_list[-1]:
            print()
    
    print("="*80)

def generate_test_data(n_samples: int = 100, beam_size: int = 5) -> Tuple[List[str], List[str]]:
    """Generate test data for evaluation."""
    # Some common drug-like molecules as targets
    target_molecules = [
        "CC(=O)OC1=CC=CC=C1C(=O)O",  # Aspirin
        "CC1=C(C=C(C=C1)C(C)C)C(=O)O",  # Ibuprofen
        "CN1CCC23C4C1CC5=C2C(=C(C=C5)O)OC3C(C4)O",  # Morphine
        "CC1=CC=C(C=C1)C(=O)N",  # Acetanilide
        "C1=CC=C(C=C1)CO",  # Benzyl alcohol
        "CC(C)CC1=CC=C(C=C1)C(C)C(=O)O",  # Naproxen
        "CN(C)C=O",  # DMF
        "CCO",  # Ethanol
        "C1=CC=CC=C1",  # Benzene
        "CC(=O)N(C)C"  # Dimethylacetamide
    ]
    
    targets = []
    predictions = []
    
    for i in range(n_samples):
        # Select target
        target = target_molecules[i % len(target_molecules)]
        targets.append(target)
        
        # Generate predictions (mix of correct, similar, and random molecules)
        for j in range(beam_size):
            if j == 0:  # Top prediction is often correct
                predictions.append(target.replace("C", "CC", 1))
            elif j == 1:  # Second might be a variant
                predictions.append(target.replace("C", "CC", 1))
            else:  # Others are random or slightly modified
                if np.random.random() < 0.3:
                    predictions.append("invalid_smiles")
                else:
                    base_mol = target_molecules[(i + j) % len(target_molecules)]
                    predictions.append(base_mol)
    
    return targets, predictions

results_dir=/fs_mol/fjxu/Spectra/NMR/NMRPeak/results # replace to your path
weights_dir=/fs_mol/fjxu/Spectra/NMR/NMRPeak/weights # replace to your path
data_dir=/fs_mol/fjxu/Spectra/NMR/NMRPeak/data # replace to your path
dict_path=/fs_mol/fjxu/Spectra/NMR/NMRPeak/dict # replace to your path
dataset_name=$1
split=$2
eval_size=$3
batch_size=$4
use_formula_filter_flag=$5
spec_to_mol_emb_weight=$6
spec_to_spec_emb_weight=$7
spec_to_spec_rule_weight=$8
spec_to_spec_rule_c_weight=$9
nmr_type=${10}
prediction_weight_dir=${11}
retrieval_weight_dir=${12}
use_combined_scores_flag=${13}

echo "Parameters received:"
echo "Dataset Name: $dataset_name"
echo "Split: $split"
echo "Eval Size: $eval_size"
echo "NMR Type: $nmr_type"
echo "Prediction Weight Dir: $prediction_weight_dir"
echo "Retrieval Weight Dir: $retrieval_weight_dir"
echo "Use Formula Filter: $use_formula_filter_flag"
echo "Spec to Mol Embedding Weight: $spec_to_mol_emb_weight"
echo "Spec to Spec Embedding Weight: $spec_to_spec_emb_weight"
echo "Spec to Spec Rule Weight: $spec_to_spec_rule_weight"
echo "Spec to Spec Rule C Weight: $spec_to_spec_rule_c_weight"


use_formula_filter=""
if [ "$use_formula_filter_flag" = "true" ]; then use_formula_filter="--use_formula_filter"; fi

use_combined_scores=""
if [ "$use_combined_scores_flag" = "true" ]; then use_combined_scores="--use_combined_scores"; fi

python eval_retrieval.py \
  --results_dir "$results_dir" \
  --weights_dir "$weights_dir" \
  --data_dir "$data_dir" \
  --dict_path "$dict_path" \
  --dataset_name "$dataset_name" \
  --split "$split" \
  --eval_size "$eval_size" \
  --batch_size "$batch_size" \
  $use_formula_filter \
  --spec_to_mol_emb_weight "$spec_to_mol_emb_weight" \
  --spec_to_spec_emb_weight "$spec_to_spec_emb_weight" \
  --spec_to_spec_rule_weight "$spec_to_spec_rule_weight" \
  --spec_to_spec_rule_c_weight "$spec_to_spec_rule_c_weight" \
  --nmr_type "$nmr_type" \
  --prediction_weight_dir "$prediction_weight_dir" \
  --retrieval_weight_dir "$retrieval_weight_dir" \
  $use_combined_scores \
  --use_multiprocess

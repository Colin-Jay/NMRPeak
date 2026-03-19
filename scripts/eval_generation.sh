results_dir=/fs_mol/fjxu/Spectra/NMR/NMRPeak/results # replace to your path
weights_dir=/fs_mol/fjxu/Spectra/NMR/NMRPeak/weights # replace to your path
data_dir=/fs_mol/fjxu/Spectra/NMR/NMRPeak/data # replace to your path
dict_path=/fs_mol/fjxu/Spectra/NMR/NMRPeak/dict # replace to your path
dataset_name=$1
split=$2
beam_size=$3
batch_size=$4
rerank_flag=$5
use_valid_filter_flag=$6
use_unique_filter_flag=$7
use_formula_filter_flag=$8
use_nmrpeak_retrieval_flag=$9
spec_to_mol_emb_weight=${10}
spec_to_spec_emb_weight=${11}
spec_to_spec_rule_weight=${12}
spec_to_spec_rule_c_weight=${13}
nmr_type=${14}
prediction_weight_dir=${15}
retrieval_weight_dir=${16}
generation_weight_dir=${17}



echo "Parameters received:"
echo "Dataset Name: $dataset_name"
echo "Split: $split"
echo "Beam Size: $beam_size"
echo "NMR Type: $nmr_type"
echo "Prediction Weight Dir: $prediction_weight_dir"
echo "Retrieval Weight Dir: $retrieval_weight_dir"
echo "Generation Weight Dir: $generation_weight_dir"
echo "Rerank: $rerank_flag"
echo "Use Valid Filter: $use_valid_filter_flag"
echo "Use Unique Filter: $use_unique_filter_flag"
echo "Use Formula Filter: $use_formula_filter_flag"
echo "Use NMR Peak Retrieval: $use_nmrpeak_retrieval_flag"
echo "Spec to Mol Embedding Weight: $spec_to_mol_emb_weight"
echo "Spec to Spec Embedding Weight: $spec_to_spec_emb_weight"
echo "Spec to Spec Rule Weight: $spec_to_spec_rule_weight"
echo "Spec to Spec Rule C Weight: $spec_to_spec_rule_c_weight"


# 设置标志参数（store_true 的效果）
rerank=""
if [ "$rerank_flag" = "true" ]; then rerank="--rerank"; fi

use_valid_filter=""
if [ "$use_valid_filter_flag" = "true" ]; then use_valid_filter="--use_valid_filter"; fi

use_unique_filter=""
if [ "$use_unique_filter_flag" = "true" ]; then use_unique_filter="--use_unique_filter"; fi

use_formula_filter=""
if [ "$use_formula_filter_flag" = "true" ]; then use_formula_filter="--use_formula_filter"; fi

use_nmrpeak_retrieval=""
if [ "$use_nmrpeak_retrieval_flag" = "true" ]; then use_nmrpeak_retrieval="--use_nmrpeak_retrieval"; fi

# 运行 Python 脚本，并传递参数
python eval_generation.py \
  --results_dir "$results_dir" \
  --weights_dir "$weights_dir" \
  --data_dir "$data_dir" \
  --dict_path "$dict_path" \
  --dataset_name "$dataset_name" \
  --split "$split" \
  --beam_size "$beam_size" \
  --batch_size "$batch_size" \
  $rerank \
  $use_valid_filter \
  $use_unique_filter \
  $use_formula_filter \
  $use_nmrpeak_retrieval \
  --spec_to_mol_emb_weight "$spec_to_mol_emb_weight" \
  --spec_to_spec_emb_weight "$spec_to_spec_emb_weight" \
  --spec_to_spec_rule_weight "$spec_to_spec_rule_weight" \
  --spec_to_spec_rule_c_weight "$spec_to_spec_rule_c_weight" \
  --nmr_type "$nmr_type" \
  --prediction_weight_dir "$prediction_weight_dir" \
  --retrieval_weight_dir "$retrieval_weight_dir" \
  --generation_weight_dir "$generation_weight_dir" 


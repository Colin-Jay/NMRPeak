results_dir=/fs_mol/fjxu/Spectra/NMR/NMRPeak/results # replace to your path
weights_dir=/fs_mol/fjxu/Spectra/NMR/NMRPeak/weights # replace to your path
data_dir=/fs_mol/fjxu/Spectra/NMR/NMRPeak/data # replace to your path
dict_path=/fs_mol/fjxu/Spectra/NMR/NMRPeak/dict # replace to your path
dataset_name=$1
split=$2
batch_size=$3
rerank_flag=$4
nmr_type=$5
max_models=$6
prediction_weight_dir=$7
retrieval_weight_dir=$8

echo "Parameters received:"
echo "Dataset Name: $dataset_name"
echo "Split: $split"
echo "NMR Type: $nmr_type"
echo "Prediction Weight Dir: $prediction_weight_dir"
echo "Retrieval Weight Dir: $retrieval_weight_dir"
echo "Rerank: $rerank_flag"


# 设置标志参数（store_true 的效果）
rerank=""
if [ "$rerank_flag" = "true" ]; then rerank="--rerank"; fi

# 运行 Python 脚本，并传递参数
python eval_prediction.py \
  --results_dir "$results_dir" \
  --weights_dir "$weights_dir" \
  --data_dir "$data_dir" \
  --dict_path "$dict_path" \
  --dataset_name "$dataset_name" \
  --split "$split" \
  --batch_size "$batch_size" \
  $rerank \
  --nmr_type "$nmr_type" \
  --max_models $max_models \
  --prediction_weight_dir "$prediction_weight_dir" \
  --retrieval_weight_dir "$retrieval_weight_dir" 
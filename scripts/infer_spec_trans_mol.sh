dataset=$1  
data_path=/fs_mol/fjxu/Spectra/NMR/NMRPeak/data/${dataset}/lmdb_dataset # replace to your path
dict_path=/fs_mol/fjxu/Spectra/NMR/NMRPeak/dict # replace to your path
split=$2  
batch_size=$3
loss=$4
arch=$5
infer_max_len=$6
beam_size=$7
temperature=$8
saved_dir=${9}
checkpoint_path=${10}

use_cnmr=""
use_hnmr=""
use_h_nh=""
use_h_jvalue=""
use_h_category=""
use_range_shift=""
use_formula=""
use_spec_end_token=""
cnmr_flag=0
hnmr_flag=0
h_nh_flag=0
h_jvalue_flag=0
h_category_flag=0
range_shift_flag=0
formula_flag=0
spec_end_token_flag=0

for arg in "$@"; do
    case $arg in
        --use-cnmr)
            use_cnmr="--use-cnmr"
            cnmr_flag=1
            ;;
        --use-hnmr)
            use_hnmr="--use-hnmr"
            hnmr_flag=1
            ;;
        --use-h-nh)
            use_h_nh="--use-h-nh"
            h_nh_flag=1
            ;;
        --use-h-jvalue)
            use_h_jvalue="--use-h-jvalue"
            h_jvalue_flag=1
            ;;
        --use-h-category)
            use_h_category="--use-h-category"
            h_category_flag=1
            ;;
        --use-range-shift)
            use_range_shift="--use-range-shift"
            range_shift_flag=1
            ;;
        --use-formula)
            use_formula="--use-formula"
            formula_flag=1
            ;;
        --use-spec-end-token)
            use_spec_end_token="--use-spec-end-token"
            spec_end_token_flag=1
            ;;
        *)
            additional_args="$additional_args $arg"
            ;;
    esac
done

checkpoint_filename=$(basename "$checkpoint_path" | sed 's/\.[^.]*$//')

echo "task: spec_trans_mol"
echo "dataset: $dataset"
echo "split: $split"
echo "batch_size: $batch_size"
echo "loss: $loss"
echo "arch: $arch"
echo "infer_max_len: $infer_max_len"
echo "beam_size: $beam_size"
echo "temperature: $temperature"
echo "saved_dir: $saved_dir"
echo "checkpoint_path: $checkpoint_path"
echo "checkpoint_filename: $checkpoint_filename"

echo "use_cnmr: $cnmr_flag"
echo "use_hnmr: $hnmr_flag"
echo "use_h_nh: $h_nh_flag"
echo "use_h_jvalue: $h_jvalue_flag"
echo "use_h_category: $h_category_flag" 
echo "use_range_shift: $range_shift_flag" 
echo "use_formula: $formula_flag"
echo "use_spec_end_token: $spec_end_token_flag"

results_dir=${saved_dir}/infer_${split}_${checkpoint_filename}
mkdir -p ${results_dir}
echo "results_dir: $results_dir"

python ./nmrpeak/infer.py --user-dir ./nmrpeak  ${data_path}   --valid-subset ${split} \
    --results-path $results_dir  \
    --num-workers 8 --ddp-backend=c10d --batch-size $batch_size  \
    --dict-path $dict_path --task spec_trans_mol --loss $loss --arch $arch \
    --path $checkpoint_path \
    --fp16-init-scale 4 --fp16-scale-window 256 \
    --share-embedding --max-seq-len 512 \
    --infer-max-len $infer_max_len --beam-size $beam_size --temperature $temperature \
    --log-interval 50 --log-format simple --required-batch-size-multiple 1 \
    $use_cnmr $use_hnmr $use_h_nh $use_h_jvalue $use_h_category  $use_range_shift $use_formula $use_spec_end_token \
    2>&1 | tee ${results_dir}/t${temperature}_beam${beam_size}_len${infer_max_len}.log


dataset=$1  
data_path=/fs_mol/fjxu/Spectra/NMR/NMRPeak/data/${dataset}/lmdb_dataset # replace to your path
dict_path=/fs_mol/fjxu/Spectra/NMR/NMRPeak/dict # replace to your path
save_path=/fs_mol/fjxu/Spectra/NMR/NMRPeak/results/mol_trans_spec # replace to your path
n_gpu=$(nvidia-smi -L | wc -l)
n_gpu=$(( MLP_WORKER_GPU * MLP_WORKER_NUM ))
MASTER_PORT=33333

lr=$2
batch_size=$3
loss=$4
arch=$5

dropout=0.0
# warmup=0.06
update_freq=1
warmup_steps=60000
total_steps=1000000

# unimol_pretrained_path=/fs_mol/fjxu/Spectra/NMR/NMRNet_results/saved/mol_pre_all_h_220816.pt
unimol_pretrained_path=$6
unimol_pretrained_path_flag="--unimol-pretrained-path"
use_unimol_pretrained=1
if [ "$unimol_pretrained_path" == "none" ]; then
    unimol_pretrained_path=""
    use_unimol_pretrained=0
    unimol_pretrained_path_flag=""
fi

use_cnmr=""
use_hnmr=""
use_h_nh=""
use_h_jvalue=""
use_h_category=""
use_range_shift=""
use_formula=""
use_spec_end_token=""
freeze_unimol=""
cnmr_flag=0
hnmr_flag=0
h_nh_flag=0
h_jvalue_flag=0
h_category_flag=0
range_shift_flag=0
formula_flag=0
spec_end_token_flag=0
freeze_unimol_flag=0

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
        --freeze-unimol)
            freeze_unimol="--freeze-unimol"
            freeze_unimol_flag=1
            ;;
        *)
            additional_args="$additional_args $arg"
            ;;
    esac
done


echo "task: mol_trans_spec"
echo "n_gpu: $n_gpu"
echo "dataset: $dataset"
echo "lr: $lr"
echo "batch size: $batch_size"
# echo "epoch: $epoch"
echo "warmup_steps" $warmup_steps
echo "total_steps" $total_steps

echo "use_cnmr: $cnmr_flag"
echo "use_hnmr: $hnmr_flag"
echo "use_h_nh: $h_nh_flag"
echo "use_h_jvalue: $h_jvalue_flag"
echo "use_h_category: $h_category_flag" 
echo "use_range_shift: $range_shift_flag" 
echo "use_formula: $formula_flag"
echo "use_spec_end_token: $spec_end_token_flag"

echo "unimol_pretrained_path: $unimol_pretrained_path"
echo "freeze_unimol_flag: $freeze_unimol_flag"


global_batch_size=`expr $batch_size \* $n_gpu \* $update_freq`
save_dir="${save_path}/${dataset}/c${cnmr_flag}_h${hnmr_flag}_nh${h_nh_flag}_j${h_jvalue_flag}_t${h_category_flag}_r${range_shift_flag}_f${formula_flag}_e${spec_end_token_flag}/lr${lr}_bs${batch_size}_gpu${n_gpu}_unimol_pretrain${use_unimol_pretrained}_frozen${freeze_unimol_flag}_${arch}_${loss}_${warmup_steps}_${total_steps}"
if [ -d "${save_dir}" ]; then
    rm -rf ${save_dir}
    echo "Folder remove at: ${save_dir}"
fi
mkdir -p ${save_dir}
echo "Folder created at: ${save_dir}"

# root_path="/root/output/${dataset}/lr_${lr}_bs_${global_batch_size}_ep_${epoch}_${weight_name}_${arch}_${loss}_${warmup}"
# if [ -d "${root_path}" ]; then
#     rm -rf ${root_path}
#     echo "Folder remove at: ${root_path}"
# fi
# mkdir -p ${root_path}
# echo "Folder created at: ${root_path}"

export TORCH_NCCL_ASYNC_ERROR_HANDLING=1
export OMP_NUM_THREADS=1
# python -m torch.distributed.launch --nproc_per_node=$n_gpu --master_port=$MASTER_PORT \
export TOKENIZERS_PARALLELISM=false  

# torchrun --nnodes=2 --nproc_per_node=$n_gpu \

torchrun --nproc_per_node=$MLP_WORKER_GPU --nnodes=$MLP_WORKER_NUM  --node_rank=$MLP_ROLE_INDEX  --master_addr=$MLP_WORKER_0_HOST --master_port=$MLP_WORKER_0_PORT \
    $(which unicore-train) $data_path --user-dir ./nmrpeak  --train-subset train --valid-subset valid \
    --num-workers 8 --ddp-backend=c10d \
    --dict-path $dict_path --task mol_trans_spec --loss $loss --arch $arch  \
    --optimizer adam --adam-betas '(0.9, 0.99)' --adam-eps 1e-6 --clip-norm 1.0  \
    --lr-scheduler polynomial_decay --lr $lr  --batch-size $batch_size \
    --warmup-updates $warmup_steps --total-num-update $total_steps --max-update $total_steps \
    --save-interval-updates 10000 --validate-interval-updates 10000 --keep-interval-updates 100  \
    --update-freq $update_freq --seed 1 --tensorboard-logdir ${save_dir}/tsb \
    --fp16 --fp16-init-scale 4 --fp16-scale-window 256 \
    --max-seq-len 512 $unimol_pretrained_path_flag $unimol_pretrained_path  $freeze_unimol  \
    --log-interval 1000 --log-format simple \
    --keep-last-epochs 1 --no-epoch-checkpoints  --best-checkpoint-metric token_acc  --maximize-best-checkpoint-metric \
    --save-dir "${save_dir}"  \
    $use_cnmr $use_hnmr $use_h_nh $use_h_jvalue $use_h_category  $use_range_shift $use_formula $use_spec_end_token \
    2>&1 | tee  ${save_dir}/finetune.log \

# --save-dir $save_dir \
    #    --best-checkpoint-metric sentence_acc  \

#  --finetune-from-model "${weight_path}/${weight_name}.pt"
    #    --optimizer adam --adam-betas '(0.9, 0.99)' --adam-eps 1e-6 --clip-norm 1.0 \
# --weight-decay 0.1
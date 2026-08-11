export CUDA_VISIBLE_DEVICES=0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PARENT_DIR="$(dirname "$SCRIPT_DIR")"
PARENT_DIR="$(dirname "$PARENT_DIR")"

SYN_DATA=/data/hulk/jiacheng/Information_vanishing_solution/generated_data/syn_data/cifar100/schedule_LLGG_2kiter_ipc10
FKD_PATH=/data/hulk/jiacheng/Information_vanishing_solution/generated_data/new_labels/cifar100/schedule_LLGG_2kiter_ensemble_rrc_e39_rc_e50
MODEL1=/data/hulk/jiacheng/Information_vanishing_solution/pretrained_models/cifar100/resnet18_e50_rrc/snapshots/ResNet18_ep0039.pth
MODEL2=/data/hulk/jiacheng/Information_vanishing_solution/pretrained_models/cifar100/resnet18_e50_rc/snapshots/ResNet18_ep0050.pth

python $PARENT_DIR/relabel.py \
    --syn-data-path $SYN_DATA \
    --fkd-path $FKD_PATH \
    --multi-model \
    --model-choice $MODEL1 $MODEL2 \
    -b 16 \
    -j 10 \
    --dataset-name cifar100 \
    --eval-mode F \
    --epochs 300 \
    --fkd-seed 42 \
    --min-scale-crops 0.08 \
    --max-scale-crops 1 \
    --use-fp16 \
    --mode 'fkd_save' \
    --mix-type 'cutmix'

#!/bin/bash
# s2: recover_global with BN skip window
# Global model: resnet18_e50_rc  IPC: 10
# Usage: CUDA_VISIBLE_DEVICES=0 bash s2.sh

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECOVER_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"
FADRM_DIR="$(dirname "$RECOVER_DIR")"
RELABEL_DIR="$FADRM_DIR/relabel"
VALIDATE_DIR="$FADRM_DIR/validate"

source "$SCRIPT_DIR/constants.sh"

IPC=10
MODEL=ResNet18
DATASET=tiny_imagenet
GLOBAL_CKPT=$Main_Data_Path/pretrained_models/tiny-imagenet/resnet18_e50_rc/snapshots/ResNet18_ep0050.pth
EXP_NAME="s2_ipc${IPC}"

syn_data_dir=$Main_Data_Path/generated_data/syn_data/$DATASET
fkd_dir=$Main_Data_Path/generated_data/new_labels/$DATASET
patch_dir_full=$patch_dir/$DATASET
VAL_OUTPUT=$Main_Data_Path/generated_data/validate_output
mkdir -p "$SCRIPT_DIR/logs"

echo "=== Step 1: Recover ==="
python -u "$RECOVER_DIR/recover_global.py" \
    --exp-name $EXP_NAME \
    --dataset-name $DATASET \
    --teacher-model-list $GLOBAL_CKPT \
    --pretrained-model-type offline \
    --alpha 0.5 \
    --scale-min 0.2 \
    --input-size-lis 64 64 64 64 \
    --optimization-budgets 500 500 500 500 \
    --apply-data-augmentation \
    --batch-size $bs \
    --lr 0.25 \
    --r-bn 0.01 \
    --ratio-threshold 0.4 \
    --syn-data-path $syn_data_dir \
    --patch-dir $patch_dir_full \
    --store-best-images \
    --ipc-start 0 \
    --ipc-end $IPC \
    --initialisation-method Patches \
    --patch-diff medium \
    > $SCRIPT_DIR/logs/${EXP_NAME}_recover.log 2>&1

echo "=== Step 2: Relabel ==="
python -u "$RELABEL_DIR/relabel.py" \
    --syn-data-path $syn_data_dir/$EXP_NAME \
    --multi-model \
    --model-choice $GLOBAL_CKPT \
    --fkd-path $fkd_dir/$EXP_NAME \
    --dataset-name $DATASET \
    --epochs 300 \
    --min-scale-crops 0.2 \
    --max-scale-crops 1 \
    --use-fp16 \
    --eval-mode F \
    --mode fkd_save \
    --fkd-seed 42 \
    --mix-type cutmix \
    -b $bs \
    -j 10 \
    > $SCRIPT_DIR/logs/${EXP_NAME}_relabel.log 2>&1

echo "=== Step 3: Validate ==="
mkdir -p "$VAL_OUTPUT"
python -u "$VALIDATE_DIR/train_fkd.py" \
    --model $MODEL \
    --ipc $IPC \
    --exp-name $EXP_NAME \
    --original-data-path $syn_data_dir/$EXP_NAME \
    --fkd-path ${fkd_dir}/${EXP_NAME}_bs${bs}_ipc${IPC} \
    --output-dir $VAL_OUTPUT \
    --batch-size $bs \
    --epochs 300 \
    --dataset-name $DATASET \
    --gradient-accumulation-steps 1 \
    --mix-type cutmix \
    --cos \
    -j 10 \
    -T 20 \
    --val-dir $val_dir/$DATASET \
    --wandb \
    --wandb-project $DATASET \
    > $SCRIPT_DIR/logs/${EXP_NAME}_validate.log 2>&1

echo "[Done] $EXP_NAME"

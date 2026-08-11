#!/bin/bash
# s2-prune: BN Taylor pruning + recover_ratio pipeline
# Global model: resnet18_e50_rc  IPC: 10
# Usage: CUDA_VISIBLE_DEVICES=0 bash s2-prune.sh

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
LOCAL_CKPT=$Main_Data_Path/pretrained_models/tiny-imagenet/resnet18_e50_rc/snapshots/ResNet18_ep0050.pth
GLOBAL_CKPT=$Main_Data_Path/pretrained_models/tiny-imagenet/resnet18_e50_rc/snapshots/ResNet18_ep0050.pth
EXP_NAME="s2-prune_ipc${IPC}"

SYN_BASE=$Main_Data_Path/generated_data/syn_data/$DATASET
SYN_DATA=$SYN_BASE/$EXP_NAME
FKD_PATH=$Main_Data_Path/generated_data/new_labels/$DATASET/$EXP_NAME
FKD_ACTUAL=${FKD_PATH}_bs${bs}_ipc${IPC}
VAL_OUTPUT=$Main_Data_Path/generated_data/validate_output
BN_CONFIG_PATH="$SCRIPT_DIR/logs/${EXP_NAME}_bn_config.json"
mkdir -p "$SCRIPT_DIR/logs"

echo "========================================================"
echo "  s2-prune tiny_imagenet  exp=$EXP_NAME"
echo "========================================================"

echo "=== Step 0: BN Taylor analysis ==="
python -u "$RECOVER_DIR/analyze_bn_taylor.py" \
    --dataset-name $DATASET \
    --global-model $MODEL \
    --global-model-path $GLOBAL_CKPT \
    --input-size-lis 64 64 64 64 \
    --patch-dir $patch_dir/$DATASET \
    --patch-diff medium \
    --keep-ratio 0.6 \
    --n-samples 5000 \
    --batch-size 8 \
    --output "$BN_CONFIG_PATH" \
    > $SCRIPT_DIR/logs/${EXP_NAME}_bn_analysis.log 2>&1
echo "[Step 0 done] BN config saved to $BN_CONFIG_PATH"

echo "=== Step 1: Recover ==="
python -u "$RECOVER_DIR/recover_ratio.py" \
    --exp-name $EXP_NAME \
    --dataset-name $DATASET \
    --local-model $MODEL \
    --local-model-path $LOCAL_CKPT \
    --global-model $MODEL \
    --global-model-path $GLOBAL_CKPT \
    --ratio-threshold 0.4 \
    --local-min-scale 0.2 \
    --alpha 0.5 \
    --input-size-lis 64 64 64 64 \
    --optimization-budgets 500 500 500 500 \
    --apply-data-augmentation \
    --batch-size $bs \
    --lr 0.25 \
    --r-bn-global 0.01 \
    --syn-data-path $SYN_BASE \
    --patch-dir $patch_dir/$DATASET \
    --store-best-images \
    --ipc-start 0 \
    --ipc-end $IPC \
    --initialisation-method Patches \
    --patch-diff medium \
    --bn-pruning-config "$BN_CONFIG_PATH" \
    > $SCRIPT_DIR/logs/${EXP_NAME}_recover.log 2>&1

echo "=== Step 2: Relabel ==="
python -u "$RELABEL_DIR/relabel.py" \
    --syn-data-path $SYN_DATA \
    --multi-model \
    --model-choice $GLOBAL_CKPT \
    --fkd-path $FKD_PATH \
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
    --original-data-path $SYN_DATA \
    --fkd-path $FKD_ACTUAL \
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

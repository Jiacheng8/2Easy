#!/bin/bash
# Original global model recovery using recover.py
# Global models (online): ResNet18, Densenet121, MobileNetV2, ShuffleNetV2
# IPC: 50
#
# Usage: CUDA_VISIBLE_DEVICES=0 bash orig_ensemble-online.sh

set -e
export CUDA_VISIBLE_DEVICES=5
# ---------------------------------------------------------------------------
# Directory resolution
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECOVER_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"
FADRM_DIR="$(dirname "$RECOVER_DIR")"
RELABEL_DIR="$FADRM_DIR/relabel"
VALIDATE_DIR="$FADRM_DIR/validate"

source "$SCRIPT_DIR/constants.sh"
source "$FADRM_DIR/config.sh"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
IPC=50
MODEL=ResNet101
DATASET=imagenet1k

GLOBAL_MODELS=(
    ResNet18
    Densenet121
    MobileNetV2
    ShuffleNetV2
)

EXP_NAME="orig-online-ensemble_ipc${IPC}"

SYN_BASE=$Main_Data_Path/generated_data/syn_data/$DATASET
SYN_DATA=$SYN_BASE/$EXP_NAME
FKD_PATH=$Main_Data_Path/generated_data/new_labels/$DATASET/$EXP_NAME
FKD_ACTUAL=${FKD_PATH}_bs16_ipc${IPC}
VAL_OUTPUT=$Main_Data_Path/generated_data/validate_output
patch_dir_full=$patch_dir/$DATASET
mkdir -p "$SCRIPT_DIR/logs"

echo "========================================================"
echo "  Original ensemble model recovery (online)"
echo "  exp=$EXP_NAME"
echo "========================================================"

# if [ ! -f "$CKPT_DENSENET121" ]; then
#     echo "Waiting for DenseNet121 checkpoint: $CKPT_DENSENET121"
#     while [ ! -f "$CKPT_DENSENET121" ]; do
#         sleep 300
#     done
#     echo "Detected DenseNet121 checkpoint: $CKPT_DENSENET121"
# fi

# ---------------------------------------------------------------------------
# Step 1: Recover
# ---------------------------------------------------------------------------
echo "========================================================"
echo "  Step 1: Recovery  exp=$EXP_NAME"
echo "========================================================"

python -u "$RECOVER_DIR/recover.py" \
    --exp-name               "$EXP_NAME" \
    --dataset-name           $DATASET \
    --teacher-model-list     "${GLOBAL_MODELS[@]}" \
    --pretrained-model-type  online \
    --alpha                  0.5 \
    --scale-min              0.08 \
    --input-size-lis         224 224 224 224 \
    --optimization-budgets   500 500 500 500 \
    --apply-data-augmentation \
    --batch-size             $bs \
    --lr                     0.25 \
    --r-bn                   0.01 \
    --syn-data-path          $SYN_BASE \
    --patch-dir              $patch_dir_full \
    --store-best-images \
    --ipc-start              0 \
    --ipc-end                $IPC \
    --initialisation-method  Patches \
    --patch-diff             medium \
    2>&1 | tee "$SCRIPT_DIR/logs/${EXP_NAME}_recover.log"


# ---------------------------------------------------------------------------
# Step 2: Relabel
# ---------------------------------------------------------------------------
echo "========================================================"
echo "  Step 2: Relabeling  exp=$EXP_NAME"
echo "========================================================"
if [ -d "$FKD_ACTUAL" ] && [ -n "$(ls -A "$FKD_ACTUAL" 2>/dev/null)" ]; then
    echo "  [SKIP] FKD labels already exist: $FKD_ACTUAL"
else
    python -u "$RELABEL_DIR/relabel.py" \
        --syn-data-path      "$SYN_DATA" \
        --multi-model \
        --online \
        --model-choice       "${GLOBAL_MODELS[@]}" \
        --fkd-path           "$FKD_PATH" \
        --dataset-name       $DATASET \
        --epochs             300 \
        --min-scale-crops    0.08 \
        --max-scale-crops    1 \
        --use-fp16 \
        --eval-mode          F \
        --mode               fkd_save \
        --fkd-seed           42 \
        --mix-type           cutmix \
        -b                   16 \
        -j                   10 \
        2>&1 | tee "$SCRIPT_DIR/logs/${EXP_NAME}_relabel.log"
fi

# ---------------------------------------------------------------------------
# Step 3: Validate
# ---------------------------------------------------------------------------
echo "========================================================"
echo "  Step 3: Validate  exp=$EXP_NAME"
echo "========================================================"
mkdir -p "$VAL_OUTPUT"
python -u "$VALIDATE_DIR/train_fkd.py" \
    --model              $MODEL \
    --ipc                $IPC \
    --exp-name           "$EXP_NAME" \
    --original-data-path "$SYN_DATA" \
    --fkd-path           "$FKD_ACTUAL" \
    --output-dir         "$VAL_OUTPUT" \
    --batch-size         16 \
    --epochs             300 \
    --dataset-name       $DATASET \
    --gradient-accumulation-steps 1 \
    --mix-type           cutmix \
    --cos \
    -j                   10 \
    -T                   20 \
    --val-dir            $val_dir/$DATASET \
    --wandb \
    --wandb-project      $DATASET \
    --wandb-entity       FADRM \
    2>&1 | tee "$SCRIPT_DIR/logs/${EXP_NAME}_validate.log"

echo "[Done] $EXP_NAME"

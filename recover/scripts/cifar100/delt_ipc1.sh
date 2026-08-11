#!/bin/bash
# DELT recovery for cifar100
# IPC: 1
#
# Usage: CUDA_VISIBLE_DEVICES=0 bash delt_ipc1.sh

set -e
export CUDA_VISIBLE_DEVICES=1
# ---------------------------------------------------------------------------
# Directory resolution
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECOVER_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"
FADRM_DIR="$(dirname "$RECOVER_DIR")"
RELABEL_DIR="$FADRM_DIR/relabel"
VALIDATE_DIR="$FADRM_DIR/validate"

source "$SCRIPT_DIR/constants.sh"
val_dir=/data/hulk/jiacheng/Common/test_data/cifar100

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
IPC=1
BS=16
DATASET=cifar100

GLOBAL_MODELS=(
    ResNet18
)

EXP_NAME="DELT"

SYN_BASE=$Main_Data_Path/generated_data/syn_data/$DATASET
SYN_DATA=$SYN_BASE/${EXP_NAME}_ipc${IPC}
FKD_PATH=$Main_Data_Path/generated_data/new_labels/$DATASET/$EXP_NAME
FKD_ACTUAL=${FKD_PATH}_bs${BS}_ipc${IPC}
VAL_OUTPUT=$Main_Data_Path/generated_data/validate_output
mkdir -p "$SCRIPT_DIR/logs"

echo "========================================================"
echo "  DELT recovery (online)"
echo "  exp=$EXP_NAME"
echo "========================================================"


# ---------------------------------------------------------------------------
# Step 2: Relabel
# ---------------------------------------------------------------------------
echo "========================================================"
echo "  Step 2: Relabeling  exp=$EXP_NAME"
echo "========================================================"
python -u "$RELABEL_DIR/relabel.py" \
    --syn-data-path      "$SYN_DATA" \
    --multi-model \
    --online \
    --model-choice       "${GLOBAL_MODELS[@]}" \
    --fkd-path           "$FKD_PATH" \
    --dataset-name       $DATASET \
    --epochs             1000 \
    --min-scale-crops    0.08 \
    --max-scale-crops    1 \
    --use-fp16 \
    --eval-mode          T \
    --mode               fkd_save \
    --fkd-seed           42 \
    --mix-type           cutmix \
    -b                   $BS \
    -j                   10 \
    2>&1 | tee "$SCRIPT_DIR/logs/${EXP_NAME}_relabel.log"

# ---------------------------------------------------------------------------
# Step 3: Validate
# ---------------------------------------------------------------------------
mkdir -p "$VAL_OUTPUT"
for MODEL in ResNet18 ResNet50 ResNet101; do
    echo "========================================================"
    echo "  Step 3: Validate  exp=$EXP_NAME  model=$MODEL"
    echo "========================================================"
    python -u "$VALIDATE_DIR/train_fkd.py" \
        --model              $MODEL \
        --ipc                $IPC \
        --exp-name           "${EXP_NAME}_${MODEL}" \
        --original-data-path "$SYN_DATA" \
        --fkd-path           "$FKD_ACTUAL" \
        --output-dir         "$VAL_OUTPUT" \
        --batch-size         $BS \
        --epochs             1000 \
        --dataset-name       $DATASET \
        --gradient-accumulation-steps 1 \
        --mix-type           cutmix \
        --cos \
        -j                   4 \
        -T                   20 \
        --val-dir            $val_dir \
        --wandb \
        --wandb-project      cifar100 \
        --wandb-entity       FADRM \
        2>&1 | tee "$SCRIPT_DIR/logs/${EXP_NAME}_${MODEL}_validate.log"

    echo "[Done] $EXP_NAME  model=$MODEL"
done

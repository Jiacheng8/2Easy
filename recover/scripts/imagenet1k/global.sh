#!/bin/bash
# global.sh for imagenet1k
# Full-alignment BN (no pruning) + recover_global pipeline
#
# Key settings:
#   alpha         0.5
#   r-bn          0.01

set -e
export CUDA_VISIBLE_DEVICES=5

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECOVER_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"
FADRM_DIR="$(dirname "$RECOVER_DIR")"
RELABEL_DIR="$FADRM_DIR/relabel"
VALIDATE_DIR="$FADRM_DIR/validate"

source "$SCRIPT_DIR/constants.sh"

# ---------------------------------------------------------------------------
IPC=10
MODEL=ResNet18
DATASET=imagenet1k

GLOBAL_CKPT=/data/hulk/jiacheng/Information_vanishing_solution/pretrained_models/imagenet1k/resnet18_e90_rc/snapshots/ResNet18_ep0090.pth

EXP_NAME="global-0.6_ipc${IPC}"
Recover_NAME="$EXP_NAME"

SYN_BASE=$Main_Data_Path/generated_data/syn_data/$DATASET
SYN_DATA=$SYN_BASE/$Recover_NAME
FKD_PATH=$Main_Data_Path/generated_data/new_labels/$DATASET/$EXP_NAME
FKD_ACTUAL=${FKD_PATH}_bs${bs}_ipc${IPC}
VAL_OUTPUT=$Main_Data_Path/generated_data/validate_output

mkdir -p "$SCRIPT_DIR/logs"
echo "========================================================"
echo "  global imagenet1k: full-BN  alpha=0.5  r-bn=0.01  exp=$EXP_NAME"
echo "========================================================"

# ---------------------------------------------------------------------------
# Step 1: Recover
# ---------------------------------------------------------------------------
python -u "$RECOVER_DIR/recover_global.py" \
    --exp-name              "$EXP_NAME" \
    --dataset-name          $DATASET \
    --teacher-model-list    $GLOBAL_CKPT \
    --pretrained-model-type offline \
    --alpha                 0.5 \
    --input-size-lis        224 224 224 224 \
    --optimization-budgets  500 500 500 500 \
    --apply-data-augmentation \
    --batch-size            $bs \
    --lr                    0.25 \
    --bn-skip-ratio-start 0 \
    --bn-skip-ratio-end 0.6 \
    --r-bn                  0.01 \
    --scale-min             0.08 \
    --syn-data-path         $SYN_BASE \
    --patch-dir             $patch_dir/$DATASET \
    --store-best-images \
    --ipc-start             0 \
    --ipc-end               $IPC \
    --initialisation-method Patches \
    --patch-diff            medium \
    2>&1 | tee "$SCRIPT_DIR/logs/${EXP_NAME}_recover.log"

# ---------------------------------------------------------------------------
# Step 2: Relabel
# ---------------------------------------------------------------------------
python -u "$RELABEL_DIR/relabel.py" \
    --syn-data-path      "$SYN_DATA" \
    --fkd-path           "$FKD_PATH" \
    --multi-model \
    --model-choice       $GLOBAL_CKPT \
    --dataset-name       $DATASET \
    --epochs             300 \
    --min-scale-crops    0.08 \
    --max-scale-crops    1 \
    --use-fp16 \
    --eval-mode          F \
    --mode               fkd_save \
    --fkd-seed           42 \
    --mix-type           cutmix \
    -b                   $bs \
    -j                   10 \
    2>&1 | tee "$SCRIPT_DIR/logs/${EXP_NAME}_relabel.log"

# ---------------------------------------------------------------------------
# Step 3: Validate
# ---------------------------------------------------------------------------
mkdir -p "$VAL_OUTPUT"
python -u "$VALIDATE_DIR/train_fkd.py" \
    --model              $MODEL \
    --ipc                $IPC \
    --exp-name           "$EXP_NAME" \
    --original-data-path "$SYN_DATA" \
    --fkd-path           "$FKD_ACTUAL" \
    --output-dir         "$VAL_OUTPUT" \
    --batch-size         $bs \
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
    2>&1 | tee "$SCRIPT_DIR/logs/${EXP_NAME}_validate.log"

echo "[Done] $EXP_NAME"

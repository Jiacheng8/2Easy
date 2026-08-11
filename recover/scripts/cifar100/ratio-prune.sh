#!/bin/bash
# prune_then_recover_v2.sh  — more BN layers + global-model bias
#
# Key differences vs baseline:
#   n-keep        8  →  12     (keep more BN layers, less aggressive pruning)
#   alpha         0.5 → 0.3    (down-weight local model, trust global more)
#   r-bn-global   0.01 → 0.001 (lighter BN reg, let optimisation breathe)
#
# Hypothesis: with more BN layers providing signal and lighter reg, the
# optimizer has more freedom to match global distribution.

set -e
export CUDA_VISIBLE_DEVICES=0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECOVER_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"
FADRM_DIR="$(dirname "$RECOVER_DIR")"
RELABEL_DIR="$FADRM_DIR/relabel"
VALIDATE_DIR="$FADRM_DIR/validate"

source "$SCRIPT_DIR/constants.sh"
val_dir=/data/hulk/jiacheng/Common/test_data/cifar100

# ---------------------------------------------------------------------------
IPC=10
MODEL=ResNet18
DATASET=cifar100

LOCAL_CKPT=$Main_Data_Path/pretrained_models/cifar100/resnet18_e50_rc/snapshots/ResNet18_ep0050.pth
GLOBAL_CKPT=$Main_Data_Path/pretrained_models/cifar100/resnet18_e50_rc/snapshots/ResNet18_ep0050.pth

EXP_NAME="s2-prune_kr60_ul0.7_ipc${IPC}"
Recover_NAME="$EXP_NAME"

SYN_BASE=$Main_Data_Path/generated_data/syn_data/$DATASET
SYN_DATA=$SYN_BASE/$Recover_NAME
FKD_PATH=$Main_Data_Path/generated_data/new_labels/$DATASET/$EXP_NAME
FKD_ACTUAL=${FKD_PATH}_bs16_ipc${IPC}
VAL_OUTPUT=$Main_Data_Path/generated_data/validate_output
BN_CONFIG_PATH="$SCRIPT_DIR/logs/${EXP_NAME}_bn_config.json"

mkdir -p "$SCRIPT_DIR/logs"
echo "========================================================"
echo "  v2: n-keep=12  alpha=0.3  r-bn-global=0.001  exp=$EXP_NAME"
echo "========================================================"

# ---------------------------------------------------------------------------
# Step 0: BN Taylor analysis
# ---------------------------------------------------------------------------
python -u "$RECOVER_DIR/analyze_bn_taylor.py" \
    --dataset-name      $DATASET \
    --global-model      $MODEL \
    --global-model-path $GLOBAL_CKPT \
    --input-size-lis    32 32 32 32 \
    --patch-dir         $patch_dir/$DATASET \
    --patch-diff        medium \
    --keep-ratio        0.6 \
    --n-samples         5000 \
    --batch-size        8 \
    --output            "$BN_CONFIG_PATH" \
    2>&1 | tee "$SCRIPT_DIR/logs/${EXP_NAME}_bn_analysis.log"

echo "[Step 0 done] BN config saved to $BN_CONFIG_PATH"

# ---------------------------------------------------------------------------
# Step 1: Recover
# ---------------------------------------------------------------------------
python -u "$RECOVER_DIR/recover_ratio.py" \
    --exp-name              "$EXP_NAME" \
    --dataset-name          $DATASET \
    --local-model           $MODEL \
    --local-model-path      $LOCAL_CKPT \
    --global-model          $MODEL \
    --global-model-path     $GLOBAL_CKPT \
    --ratio-threshold       0.7 \
    --local-min-scale       0.2 \
    --alpha                 0.5 \
    --input-size-lis        32 32 32 32 \
    --optimization-budgets  500 500 500 500 \
    --apply-data-augmentation \
    --batch-size            $bs \
    --lr                    0.25 \
    --r-bn-global           0.01 \
    --syn-data-path         $SYN_BASE \
    --patch-dir             $patch_dir/$DATASET \
    --store-best-images \
    --ipc-start             0 \
    --ipc-end               $IPC \
    --initialisation-method Patches \
    --patch-diff            medium \
    --bn-pruning-config     "$BN_CONFIG_PATH" \
    2>&1 | tee "$SCRIPT_DIR/logs/${EXP_NAME}_recover.log"

# ---------------------------------------------------------------------------
# Step 2: Relabel
# ---------------------------------------------------------------------------
python -u "$RELABEL_DIR/relabel.py" \
    --syn-data-path      "$SYN_DATA" \
    --teacher-model-name $GLOBAL_CKPT \
    --fkd-path           "$FKD_PATH" \
    --dataset-name       $DATASET \
    --epochs             300 \
    --min-scale-crops    0.2 \
    --max-scale-crops    1 \
    --use-fp16 \
    --eval-mode          F \
    --mode               fkd_save \
    --fkd-seed           42 \
    --mix-type           cutmix \
    -b                   16 \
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
    --batch-size         16 \
    --epochs             300 \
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
    2>&1 | tee "$SCRIPT_DIR/logs/${EXP_NAME}_validate.log"

echo "[Done] $EXP_NAME"

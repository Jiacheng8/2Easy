#!/bin/bash
# grad-cosine-log.sh
# Runs recover_adapt-need_vis.py to log CE loss of all teacher models at
# every ce-log-interval iterations (observational only, no gradient impact).
# Produces ce_loss_log_ipc*.json alongside grad_conflict_log and r_feature_log.
# No relabel/validate steps.
#
# Usage:
#   bash grad-cosine-log.sh [IPC_START] [IPC_END] [CE_LOG_INTERVAL]
#   Defaults: IPC_START=0  IPC_END=1  CE_LOG_INTERVAL=20

set -e
export CUDA_VISIBLE_DEVICES=0

# ---------------------------------------------------------------------------
# Directory resolution
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECOVER_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"

source "$SCRIPT_DIR/constants.sh"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
IPC_START=${1:-0}
IPC_END=${2:-1}
CE_LOG_INTERVAL=${3:-20}

DATASET=cifar100

CKPT_RESNET18=/data/hulk/jiacheng/FADRM_data/pretrained_models/cifar100_pretrained_models/ResNet18.pth
CKPT_DENSENET121=/data/hulk/jiacheng/FADRM_data/pretrained_models/cifar100_pretrained_models/Densenet121.pth
CKPT_MOBILENETV2=/data/hulk/jiacheng/FADRM_data/pretrained_models/cifar100_pretrained_models/MobileNetV2.pth
CKPT_SHUFFLENETV2=/data/hulk/jiacheng/FADRM_data/pretrained_models/cifar100_pretrained_models/ShuffleNetV2_0_5.pth

GLOBAL_CKPT=(
    "$CKPT_RESNET18"
    "$CKPT_DENSENET121"
    "$CKPT_MOBILENETV2"
    "$CKPT_SHUFFLENETV2"
)

BN_SCORE_TYPE=mismatch_only
BN_SELECTION_MODE=coverage
BN_SELECTION_COVERAGE=(
    0.5  # ResNet18
    0.5  # DenseNet121
    0.5  # MobileNetV2
    0.5  # ShuffleNetV2
)
BN_SELECTION_MIN_LAYERS=1

EXP_NAME="grad-cosine_vis"
SYN_BASE=$Main_Data_Path/generated_data/syn_data/$DATASET

mkdir -p "$SCRIPT_DIR/logs"

echo "========================================================"
echo "  grad-cosine-log"
echo "  ipc-start=$IPC_START  ipc-end=$IPC_END"
echo "  ce-log-interval=$CE_LOG_INTERVAL"
echo "  exp=$EXP_NAME"
echo "  output=$SYN_BASE/$EXP_NAME"
echo "========================================================"

python -u "$RECOVER_DIR/recover_adapt-need_vis.py" \
    --exp-name                  "$EXP_NAME" \
    --dataset-name              $DATASET \
    --teacher-model-list \
        "${GLOBAL_CKPT[@]}" \
    --pretrained-model-type     offline \
    --alpha                     0.5 \
    --scale-min                 0.2 \
    --input-size-lis            32 32 32 32 \
    --optimization-budgets      500 500 500 500 \
    --apply-data-augmentation \
    --batch-size                $bs \
    --lr                        0.25 \
    --r-bn                      0.01 \
    --bn-skip-ratio-start       0 \
    --bn-skip-ratio-end         1 \
    --bn-score-type             "$BN_SCORE_TYPE" \
    --bn-selection-mode         "$BN_SELECTION_MODE" \
    --bn-selection-coverage \
        "${BN_SELECTION_COVERAGE[@]}" \
    --bn-score-interval         5 \
    --bn-selection-min-layers   "$BN_SELECTION_MIN_LAYERS" \
    --ce-log-interval           "$CE_LOG_INTERVAL" \
    --syn-data-path             $SYN_BASE \
    --initialisation-method     Patches \
    --patch-diff                medium \
    --patch-dir                 $patch_dir/$DATASET \
    --ipc-start                 $IPC_START \
    --ipc-end                   $IPC_END \
    2>&1 | tee "$SCRIPT_DIR/logs/${EXP_NAME}_recover.log"

echo "========================================================"
echo "  Done. Logs saved under $SYN_BASE/$EXP_NAME/"
echo "    ce_loss_log_ipc*.json"
echo "    grad_conflict_log_ipc*.json"
echo "    r_feature_log_ipc*.json"
echo "========================================================"

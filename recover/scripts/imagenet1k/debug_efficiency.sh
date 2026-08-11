#!/bin/bash
# debug_efficiency.sh — profile BN-only vs CE-only backward passes in recover_adapt.py
#
# This script runs recovery only. When --profiler-bn-backward is enabled,
# recover_adapt.py will:
# 1. wait until the first iteration of the second class batch
# 2. profile backward pass A (BN loss only)
# 3. profile backward pass B (CE loss only)
# 4. save trace_pass_A.json and trace_pass_B.json
# 5. exit immediately for a clean profiling run

set -euo pipefail

export CUDA_VISIBLE_DEVICES=5

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECOVER_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"
FADRM_DIR="$(dirname "$RECOVER_DIR")"

source "$SCRIPT_DIR/constants.sh"
source "$FADRM_DIR/config.sh"

DATASET=imagenet1k
MODEL=ResNet18
SEED=42
IPC=1

GLOBAL_CKPT=/data/hulk/jiacheng/Information_vanishing_solution/pretrained_models/imagenet1k/resnet18_e90_rc/snapshots/ResNet18_ep0090.pth

ALPHA=0.5
LR=0.25
R_BN=0.01
BN_SAMPLE_RATIO=1
BN_SKIP_RATIO_START=0
BN_SKIP_RATIO_END=1
SCALE_MIN=0.08

EXP_NAME="debug-efficiency_${MODEL}_seed${SEED}_ipc${IPC}"
SYN_BASE="$Main_Data_Path/generated_data/syn_data/$DATASET"
SYN_DATA="$SYN_BASE/$EXP_NAME"
LOG_DIR="$SCRIPT_DIR/logs"
LOG_FILE="$LOG_DIR/${EXP_NAME}.log"

mkdir -p "$LOG_DIR"
mkdir -p "$SYN_BASE"

echo "========================================================"
echo "  Debug efficiency analysis"
echo "  dataset=$DATASET  model=$MODEL  seed=$SEED  ipc=$IPC"
echo "  exp=$EXP_NAME"
echo "  traces will be written to $SYN_DATA"
echo "========================================================"

python -u "$RECOVER_DIR/recover_adapt.py" \
    --exp-name               "$EXP_NAME" \
    --dataset-name           "$DATASET" \
    --teacher-model-list     "$GLOBAL_CKPT" \
    --pretrained-model-type  offline \
    --alpha                  "$ALPHA" \
    --scale-min              "$SCALE_MIN" \
    --input-size-lis         224 224 224 224 \
    --optimization-budgets   500 500 500 500 \
    --apply-data-augmentation \
    --batch-size             "$bs" \
    --seed                   "$SEED" \
    --lr                     "$LR" \
    --r-bn                   "$R_BN" \
    --bn-skip-ratio-start    "$BN_SKIP_RATIO_START" \
    --bn-skip-ratio-end      "$BN_SKIP_RATIO_END" \
    --bn-sample-ratio        "$BN_SAMPLE_RATIO" \
    --profiler-bn-backward \
    --syn-data-path          "$SYN_BASE" \
    --patch-dir              "$patch_dir/$DATASET" \
    --store-best-images \
    --ipc-start              0 \
    --ipc-end                "$IPC" \
    --initialisation-method  Patches \
    --patch-diff             medium \
    2>&1 | tee "$LOG_FILE"

echo "[Done] Profiling finished"
echo "Log:    $LOG_FILE"
echo "Trace A: $SYN_DATA/trace_pass_A.json"
echo "Trace B: $SYN_DATA/trace_pass_B.json"

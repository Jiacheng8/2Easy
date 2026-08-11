#!/bin/bash
# global-online-bn-coverage-analysis.sh
# Online data-dependent BN layer selection with per-iteration
# natural hierarchical clustering analysis for imagenet1k.

set -e
export CUDA_VISIBLE_DEVICES=5

# ---------------------------------------------------------------------------
# Directory resolution
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECOVER_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"
FADRM_DIR="$(dirname "$RECOVER_DIR")"

source "$SCRIPT_DIR/constants.sh"
source "$FADRM_DIR/config.sh"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
IPC=10
MODEL=ResNet18
DATASET=imagenet1k

GLOBAL_CKPT=$Main_Data_Path/pretrained_models/imagenet1k/resnet18_e90_rc/snapshots/ResNet18_ep0090.pth
REFERENCE_CLUSTER_JSON=$FADRM_DIR/squeeze/scripts/recover/bn_grad_runs/resnet18/bn_grad_similarity_metadata.json

BN_SCORE_TYPE=mismatch_only
BN_SELECTION_MODE=coverage
BN_SELECTION_COVERAGE=0.5
BN_SELECTION_MIN_LAYERS=1

BN_CLUSTER_ANALYSIS_EVERY=100
BN_CLUSTER_PRINT_EVERY=100

EXP_NAME="global-online-bn-coverage-analysis-${BN_SELECTION_COVERAGE}_ipc${IPC}"
SYN_BASE=$Main_Data_Path/generated_data/syn_data/$DATASET

mkdir -p "$SCRIPT_DIR/logs"
echo "========================================================"
echo "  online BN coverage analysis imagenet1k"
echo "  score=$BN_SCORE_TYPE  mode=$BN_SELECTION_MODE  coverage=$BN_SELECTION_COVERAGE"
echo "  cluster_analysis_every=$BN_CLUSTER_ANALYSIS_EVERY  cluster_print_every=$BN_CLUSTER_PRINT_EVERY"
echo "  reference=$REFERENCE_CLUSTER_JSON"
echo "  alpha=0.5  r-bn=0.01  exp=$EXP_NAME"
echo "========================================================"

# ---------------------------------------------------------------------------
# Step 1: Recover + cluster analysis
# ---------------------------------------------------------------------------
echo "========================================================"
echo "  Step 1: Recovery + BN cluster analysis  exp=$EXP_NAME"
echo "========================================================"
python -u "$RECOVER_DIR/recover_adapt_need-analysis.py" \
    --exp-name                  "$EXP_NAME" \
    --dataset-name              $DATASET \
    --teacher-model-list        $GLOBAL_CKPT \
    --pretrained-model-type     offline \
    --alpha                     0.5 \
    --scale-min                 0.08 \
    --input-size-lis            224 224 224 224 \
    --optimization-budgets      500 500 500 500 \
    --apply-data-augmentation \
    --batch-size                $bs \
    --lr                        0.25 \
    --r-bn                      0.01 \
    --bn-skip-ratio-start       0 \
    --bn-skip-ratio-end         0 \
    --bn-score-type             "$BN_SCORE_TYPE" \
    --bn-selection-mode         "$BN_SELECTION_MODE" \
    --bn-selection-coverage     "$BN_SELECTION_COVERAGE" \
    --bn-selection-min-layers   "$BN_SELECTION_MIN_LAYERS" \
    --bn-cluster-reference      "$REFERENCE_CLUSTER_JSON" \
    --bn-cluster-analysis-every "$BN_CLUSTER_ANALYSIS_EVERY" \
    --bn-cluster-print-every    "$BN_CLUSTER_PRINT_EVERY" \
    --syn-data-path             "$SYN_BASE" \
    --patch-dir                 "$patch_dir/$DATASET" \
    --store-best-images \
    --ipc-start                 0 \
    --ipc-end                   $IPC \
    --initialisation-method     Patches \
    --patch-diff                medium \
    2>&1 | tee "$SCRIPT_DIR/logs/${EXP_NAME}_recover.log"

echo "[Done] $EXP_NAME"

#!/bin/bash
# global-bn-score_T-ablation.sh — run 3 BN selection settings for cifar100
#
# Settings:
#   1. weighted_random
#   2. random
#   3. topk_score

set -e
export CUDA_VISIBLE_DEVICES=4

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
IPC=10
MODEL=ResNet18
DATASET=cifar100
WEIGHT_TEMPERATURE=1.0
SELECTION_STRATEGIES=(
    weighted_random
    random
    topk_score
)

GLOBAL_CKPT=$Main_Data_Path/pretrained_models/cifar100/resnet18_e50_rc/snapshots/ResNet18_ep0050.pth

ANALYSIS_TAG="global-bn-score-analysis-T1"
BASE_EXP_PREFIX="global-bn-score"

SYN_BASE=$Main_Data_Path/generated_data/syn_data/$DATASET
VAL_OUTPUT=$Main_Data_Path/generated_data/validate_output
BN_CONFIG_PATH="$SCRIPT_DIR/logs/${ANALYSIS_TAG}_ipc${IPC}_bn_config.json"

mkdir -p "$SCRIPT_DIR/logs"
mkdir -p "$VAL_OUTPUT"

echo "========================================================"
echo "  global-bn-score T ablation cifar100"
echo "  strategies=${SELECTION_STRATEGIES[*]}"
echo "  weight-temperature=$WEIGHT_TEMPERATURE"
echo "========================================================"

# ---------------------------------------------------------------------------
# Step 0: Recovery-aware BN scoring (shared by all settings)
# ---------------------------------------------------------------------------
echo "========================================================"
echo "  Step 0: Recovery-aware BN scoring"
echo "  shared config=$BN_CONFIG_PATH"
echo "========================================================"
python -u "$RECOVER_DIR/analyze_bn_score.py" \
    --dataset-name      $DATASET \
    --global-model      $MODEL \
    --global-model-path $GLOBAL_CKPT \
    --input-size-lis    32 32 32 32 \
    --patch-dir         $patch_dir/$DATASET \
    --patch-diff        medium \
    --disable-data-augmentation \
    --n-samples         50 \
    --batch-size        8 \
    --output            "$BN_CONFIG_PATH" \
    2>&1 | tee "$SCRIPT_DIR/logs/${ANALYSIS_TAG}_ipc${IPC}_bn_analysis.log"

echo "[Step 0 done] BN config saved to $BN_CONFIG_PATH"

for BN_SELECTION_STRATEGY in "${SELECTION_STRATEGIES[@]}"; do
    EXP_NAME="${BASE_EXP_PREFIX}-${BN_SELECTION_STRATEGY}-T1_ipc${IPC}"
    SYN_DATA=$SYN_BASE/$EXP_NAME
    FKD_PATH=$Main_Data_Path/generated_data/new_labels/$DATASET/$EXP_NAME
    FKD_ACTUAL=${FKD_PATH}_bs16_ipc${IPC}

    echo "========================================================"
    echo "  Running strategy=$BN_SELECTION_STRATEGY"
    echo "  exp=$EXP_NAME"
    echo "========================================================"

    # -----------------------------------------------------------------------
    # Step 1: Recover
    # -----------------------------------------------------------------------
    echo "========================================================"
    echo "  Step 1: Recovery  exp=$EXP_NAME"
    echo "========================================================"
    python -u "$RECOVER_DIR/recover_adapt_unfix.py" \
        --exp-name               "$EXP_NAME" \
        --dataset-name           $DATASET \
        --teacher-model-list     $GLOBAL_CKPT \
        --pretrained-model-type  offline \
        --alpha                  0.5 \
        --scale-min              0.2 \
        --input-size-lis         32 32 32 32 \
        --optimization-budgets   500 500 500 500 \
        --apply-data-augmentation \
        --batch-size             $bs \
        --lr                     0.25 \
        --r-bn                   0.01 \
        --bn-skip-ratio-start    0 \
        --bn-skip-ratio-end      0.6 \
        --seed                   42 \
        --syn-data-path          $SYN_BASE \
        --patch-dir              $patch_dir/$DATASET \
        --store-best-images \
        --ipc-start              0 \
        --ipc-end                $IPC \
        --initialisation-method  Patches \
        --patch-diff             medium \
        --bn-score-config        "$BN_CONFIG_PATH" \
        --bn-selection-strategy  "$BN_SELECTION_STRATEGY" \
        --weight-temperature     $WEIGHT_TEMPERATURE \
        2>&1 | tee "$SCRIPT_DIR/logs/${EXP_NAME}_recover.log"

    # -----------------------------------------------------------------------
    # Step 2: Relabel
    # -----------------------------------------------------------------------
    echo "========================================================"
    echo "  Step 2: Relabeling  exp=$EXP_NAME"
    echo "========================================================"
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

    # -----------------------------------------------------------------------
    # Step 3: Validate
    # -----------------------------------------------------------------------
    echo "========================================================"
    echo "  Step 3: Validate  exp=$EXP_NAME"
    echo "========================================================"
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
done

echo "========================================================"
echo "  All ablation runs finished"
echo "========================================================"

#!/bin/bash
# global-online-bn-score-interval.sh
# Ablation: sweep --bn-score-interval (2, 5, 10, 20) for single-teacher ResNet18 on cifar100.
# Coverage fixed at 0.5.
#
# Key settings:
#   bn-score-type      mismatch_only
#   bn-selection-mode  coverage
#   bn-selection-coverage 0.5
#   bn-score-interval  swept (2, 5, 10, 20)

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
IPC=10
MODEL=ResNet18
DATASET=cifar100

GLOBAL_CKPT=$Main_Data_Path/pretrained_models/cifar100/resnet18_e50_rc/snapshots/ResNet18_ep0050.pth

BN_SCORE_TYPE=mismatch_only
BN_SELECTION_MODE=coverage
BN_SELECTION_COVERAGE=0.5
BN_SELECTION_MIN_LAYERS=1

# Score interval values to sweep
INTERVAL_CANDIDATES=(2 5 10 20)

mkdir -p "$SCRIPT_DIR/logs"

# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------
for INTERVAL in "${INTERVAL_CANDIDATES[@]}"; do

    EXP_NAME="global-online-bn-score-interval${INTERVAL}-cov${BN_SELECTION_COVERAGE}_ipc${IPC}"

    SYN_BASE=$Main_Data_Path/generated_data/syn_data/$DATASET
    SYN_DATA=$SYN_BASE/$EXP_NAME
    FKD_PATH=$Main_Data_Path/generated_data/new_labels/$DATASET/$EXP_NAME
    FKD_ACTUAL=${FKD_PATH}_bs16_ipc${IPC}
    VAL_OUTPUT=$Main_Data_Path/generated_data/validate_output

    echo "========================================================"
    echo "  online BN score-interval cifar100"
    echo "  score=$BN_SCORE_TYPE  mode=$BN_SELECTION_MODE  coverage=$BN_SELECTION_COVERAGE  interval=$INTERVAL"
    echo "  alpha=0.5  r-bn=0.01  exp=$EXP_NAME"
    echo "========================================================"

    # -----------------------------------------------------------------------
    # Step 1: Recover
    # -----------------------------------------------------------------------
    echo "========================================================"
    echo "  Step 1: Recovery  exp=$EXP_NAME"
    echo "========================================================"
    python -u "$RECOVER_DIR/recover_adapt-need.py" \
        --exp-name                  "$EXP_NAME" \
        --dataset-name              $DATASET \
        --teacher-model-list        $GLOBAL_CKPT \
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
        --bn-skip-ratio-end         0 \
        --bn-score-type             "$BN_SCORE_TYPE" \
        --bn-selection-mode         "$BN_SELECTION_MODE" \
        --bn-selection-coverage     "$BN_SELECTION_COVERAGE" \
        --bn-selection-min-layers   "$BN_SELECTION_MIN_LAYERS" \
        --bn-score-interval         $INTERVAL \
        --syn-data-path             $SYN_BASE \
        --patch-dir                 $patch_dir/$DATASET \
        --store-best-images \
        --ipc-start                 0 \
        --ipc-end                   $IPC \
        --initialisation-method     Patches \
        --patch-diff                medium \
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

    echo "[Done] interval=$INTERVAL  exp=$EXP_NAME"
    echo ""

done

echo "========================================================"
echo "  Ablation complete. Intervals swept: ${INTERVAL_CANDIDATES[*]}"
echo "========================================================"

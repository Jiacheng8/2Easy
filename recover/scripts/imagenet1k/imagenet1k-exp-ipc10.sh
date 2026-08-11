#!/bin/bash
# ablation-coverage-ensemble-fix-r18.sh
# Ablation: sweep a single bn-selection-coverage value (same for all teachers)
# to find the optimal coverage ratio.
#
# Key settings:
#   bn-score-type            mismatch_only
#   bn-selection-mode        coverage
#   bn-selection-coverage    uniform across all teachers (swept)
#   CE/skip-BN teacher       fixed to ResNet18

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
source "$FADRM_DIR/config.sh"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
IPC=10
VALIDATE_MODELS=(ResNet50 ResNet101)
DATASET=imagenet1k

CKPT_RESNET18=$Main_Data_Path/pretrained_models/imagenet1k/resnet18_e90_rc/snapshots/ResNet18_ep0090.pth
CKPT_DENSENET121=$Main_Data_Path/pretrained_models/imagenet1k/densenet121_e90_rc/snapshots/DenseNet121_ep0090.pth
CKPT_MOBILENETV2=$Main_Data_Path/pretrained_models/imagenet1k/mobilenetv2_e90_rc/snapshots/MobileNetV2_ep0090.pth
CKPT_SHUFFLENETV2=$Main_Data_Path/pretrained_models/imagenet1k/shufflenetv2_e90_rc/snapshots/ShuffleNetV2_ep0090.pth

GLOBAL_CKPT=(
    "$CKPT_RESNET18"
    "$CKPT_DENSENET121"
    "$CKPT_MOBILENETV2"
    "$CKPT_SHUFFLENETV2"
)

BN_SCORE_TYPE=mismatch_only
BN_SELECTION_MODE=coverage
BN_SELECTION_MIN_LAYERS=1

# Coverage values to sweep (same value applied to all teachers)
COVERAGE_CANDIDATES=(0.5)

mkdir -p "$SCRIPT_DIR/logs"

# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------
for COV in "${COVERAGE_CANDIDATES[@]}"; do

    BN_SELECTION_COVERAGE=($COV $COV $COV $COV)
    EXP_NAME="ablation-bn-coverage${COV}-uniform-ensemble-fix-r18_ipc${IPC}"

    SYN_BASE=$Main_Data_Path/generated_data/syn_data/$DATASET
    SYN_DATA=$SYN_BASE/$EXP_NAME
    FKD_PATH=$Main_Data_Path/generated_data/new_labels/$DATASET/$EXP_NAME
    FKD_ACTUAL=${FKD_PATH}_bs16_ipc${IPC}
    VAL_OUTPUT=$Main_Data_Path/generated_data/validate_output

    echo "========================================================"
    echo "  [Ablation] coverage=$COV  exp=$EXP_NAME"
    echo "========================================================"

    # -----------------------------------------------------------------------
    # Step 1: Recover
    # -----------------------------------------------------------------------
    echo "--- Step 1: Recovery ---"
    python -u "$RECOVER_DIR/recover_adapt-need.py" \
        --exp-name                  "$EXP_NAME" \
        --dataset-name              $DATASET \
        --log-score-timing \
        --teacher-model-list \
            "${GLOBAL_CKPT[@]}" \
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
        --bn-selection-coverage \
            "${BN_SELECTION_COVERAGE[@]}" \
        --bn-selection-min-layers   "$BN_SELECTION_MIN_LAYERS" \
        --syn-data-path             $SYN_BASE \
        --patch-dir                 $patch_dir/$DATASET \
        --bn-score-interval 5 \
        --store-best-images \
        --ipc-start                 0 \
        --ipc-end                   $IPC \
        --initialisation-method     Patches \
        --patch-diff                medium \
        2>&1 | tee "$SCRIPT_DIR/logs/${EXP_NAME}_recover.log"

    # -----------------------------------------------------------------------
    # Step 2: Relabel
    # -----------------------------------------------------------------------
    # echo "--- Step 2: Relabeling ---"
    # python -u "$RELABEL_DIR/relabel.py" \
    #     --syn-data-path      "$SYN_DATA" \
    #     --multi-model \
    #     --model-choice \
    #         "${GLOBAL_CKPT[@]}" \
    #     --fkd-path           "$FKD_PATH" \
    #     --dataset-name       $DATASET \
    #     --epochs             300 \
    #     --min-scale-crops    0.08 \
    #     --max-scale-crops    1 \
    #     --use-fp16 \
    #     --eval-mode          F \
    #     --mode               fkd_save \
    #     --fkd-seed           42 \
    #     --mix-type           cutmix \
    #     -b                   16 \
    #     -j                   10 \
    #     2>&1 | tee "$SCRIPT_DIR/logs/${EXP_NAME}_relabel.log"

    # -----------------------------------------------------------------------
    # Step 3: Validate (ResNet18: lookup-table default; ResNet50/101: lr×eta sweep)
    # -----------------------------------------------------------------------
    echo "--- Step 3: Validate ---"
    mkdir -p "$VAL_OUTPUT"

    # ResNet18 – use lookup-table defaults (no explicit lr/eta override)
    echo "  -- Validating with model: ResNet18 --"
    # python -u "$VALIDATE_DIR/train_fkd.py" \
    #     --model              ResNet18 \
    #     --ipc                $IPC \
    #     --exp-name           "${EXP_NAME}_ResNet18" \
    #     --original-data-path "$SYN_DATA" \
    #     --fkd-path           "$FKD_ACTUAL" \
    #     --output-dir         "$VAL_OUTPUT" \
    #     --batch-size         16 \
    #     --epochs             300 \
    #     --dataset-name       $DATASET \
    #     --gradient-accumulation-steps 1 \
    #     --mix-type           cutmix \
    #     --cos \
    #     -j                   10 \
    #     -T                   20 \
    #     --val-dir            $val_dir/$DATASET \
    #     --wandb \
    #     --wandb-project      $DATASET \
    #     --wandb-entity       FADRM \
    #     2>&1 | tee "$SCRIPT_DIR/logs/${EXP_NAME}_validate_ResNet18.log"
    # echo "  [Done] model=ResNet18"

    # ResNet50 and ResNet101 – sweep over (lr, eta) settings
    LR_ETA_PAIRS=("0.001 1" "0.001 2" "0.0005 1" "0.0005 2")
    for MODEL in ResNet50 ResNet101; do
        for PAIR in "${LR_ETA_PAIRS[@]}"; do
            LR=$(echo $PAIR | awk '{print $1}')
            ETA=$(echo $PAIR | awk '{print $2}')
            VAL_EXP_NAME="${EXP_NAME}_${MODEL}_lr${LR}_eta${ETA}"
            echo "  -- Validating model=$MODEL lr=$LR eta=$ETA --"
            python -u "$VALIDATE_DIR/train_fkd.py" \
                --model              $MODEL \
                --ipc                $IPC \
                --exp-name           "$VAL_EXP_NAME" \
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
                --adamw-lr           $LR \
                --eta                $ETA \
                --val-dir            $val_dir/$DATASET \
                --wandb \
                --wandb-project      $DATASET \
                --wandb-entity       FADRM \
                2>&1 | tee "$SCRIPT_DIR/logs/${VAL_EXP_NAME}_validate.log"
            echo "  [Done] model=$MODEL lr=$LR eta=$ETA"
        done
    done

    echo "[Done] coverage=$COV  exp=$EXP_NAME"
    echo ""

done

echo "========================================================"
echo "  Ablation complete. Coverages swept: ${COVERAGE_CANDIDATES[*]}"
echo "========================================================"

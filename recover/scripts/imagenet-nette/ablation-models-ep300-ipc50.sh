#!/bin/bash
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
IPC=50
DATASET=imagenet-nette
EP=300
EP_STR=$(printf "%04d" $EP)

BN_SCORE_TYPE=mismatch_only
BN_SELECTION_MODE=coverage
BN_SELECTION_MIN_LAYERS=1

CKPT_R18=$Main_Data_Path/pretrained_models/imagenet-nette/resnet18_e300_rc/snapshots/ResNet18_ep${EP_STR}.pth
CKPT_DN121=$Main_Data_Path/pretrained_models/imagenet-nette/densenet121_e300_rc/snapshots/DenseNet121_ep${EP_STR}.pth
CKPT_MV2=$Main_Data_Path/pretrained_models/imagenet-nette/mobilenetv2_e300_rc/snapshots/MobileNetV2_ep${EP_STR}.pth
CKPT_SV2=$Main_Data_Path/pretrained_models/imagenet-nette/shufflenetv2_e300_rc/snapshots/ShuffleNetV2_ep${EP_STR}.pth

SYN_BASE=$Main_Data_Path/generated_data/syn_data/$DATASET
VAL_OUTPUT=$Main_Data_Path/generated_data/validate_output

mkdir -p "$SCRIPT_DIR/logs"

# ---------------------------------------------------------------------------
# Helper: run one model-combination
#   Usage: run_combo <tag> <ckpt1> [<ckpt2> ...]
#   TAG is embedded in EXP_NAME so it is clear which models were used.
# ---------------------------------------------------------------------------
run_combo() {
    local TAG="$1"; shift
    local CKPTS=("$@")
    local N=${#CKPTS[@]}

    # one coverage value per model
    local COVERAGES=()
    for ((i=0; i<N; i++)); do COVERAGES+=(0.5); done

    local EXP_NAME="ablation-models_${TAG}_ep${EP}_ipc${IPC}"
    local SYN_DATA=$SYN_BASE/$EXP_NAME
    local FKD_PATH=$Main_Data_Path/generated_data/new_labels/$DATASET/${EXP_NAME}
    local FKD_ACTUAL=${FKD_PATH}_bs16_ipc${IPC}

    echo "========================================================"
    echo "  exp=$EXP_NAME  (models=$TAG, n=$N)"
    echo "========================================================"

    # -------------------------------------------------------------------------
    # Step 1: Recover
    # -------------------------------------------------------------------------
    echo "--- Step 1: Recovery ---"
    python -u "$RECOVER_DIR/recover_adapt-need.py" \
        --exp-name                  "$EXP_NAME" \
        --dataset-name              $DATASET \
        --teacher-model-list        "${CKPTS[@]}" \
        --pretrained-model-type     offline \
        --alpha                     0.5 \
        --scale-min                 0.08 \
        --input-size-lis            224 224 224 224\
        --optimization-budgets      500 500 500 500\
        --apply-data-augmentation \
        --batch-size                $bs \
        --lr                        0.25 \
        --r-bn                      0.01 \
        --bn-skip-ratio-start       0 \
        --bn-skip-ratio-end         0.6 \
        --bn-score-type             "$BN_SCORE_TYPE" \
        --bn-selection-mode         "$BN_SELECTION_MODE" \
        --bn-selection-coverage     "${COVERAGES[@]}" \
        --bn-score-interval         5 \
        --bn-selection-min-layers   "$BN_SELECTION_MIN_LAYERS" \
        --syn-data-path             $SYN_BASE \
        --patch-dir                 $patch_dir/$DATASET \
        --store-best-images \
        --ipc-start                 0 \
        --ipc-end                   $IPC \
        --initialisation-method     Patches \
        --patch-diff                new \
        2>&1 | tee "$SCRIPT_DIR/logs/${EXP_NAME}_recover.log"

    # -------------------------------------------------------------------------
    # Step 2: Relabel
    # -------------------------------------------------------------------------
    echo "--- Step 2: Relabeling ---"
    python -u "$RELABEL_DIR/relabel.py" \
        --syn-data-path      "$SYN_DATA" \
        --multi-model \
        --model-choice       "${CKPTS[@]}" \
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

    # -------------------------------------------------------------------------
    # Step 3: Validate
    # -------------------------------------------------------------------------
    echo "--- Step 3: Validate ---"
    mkdir -p "$VAL_OUTPUT"
    for MODEL in ResNet18; do
        local VAL_EXP_NAME="${EXP_NAME}_single-teacher_${MODEL}"
        echo "  -- Validating model=$MODEL --"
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
            --val-dir            $val_dir/$DATASET \
            --wandb \
            --wandb-project      $DATASET \
            --wandb-entity       FADRM \
            2>&1 | tee "$SCRIPT_DIR/logs/${VAL_EXP_NAME}_validate.log"
        echo "  [Done] model=$MODEL"
    done

    echo "[Done] $EXP_NAME"
    echo "========================================================"
}

# ---------------------------------------------------------------------------
# Ablation: all 15 subsets of {r18, dn121, mv2, sv2}
# ---------------------------------------------------------------------------

# --- Singles (4) ---
# run_combo "r18"   "$CKPT_R18"
# run_combo "dn121" "$CKPT_DN121"
# run_combo "mv2"   "$CKPT_MV2"
# run_combo "sv2"   "$CKPT_SV2"

# --- Pairs (6) ---
run_combo "r18-dn121" "$CKPT_R18" "$CKPT_DN121"
run_combo "r18-mv2"   "$CKPT_R18" "$CKPT_MV2"
run_combo "r18-sv2"   "$CKPT_R18" "$CKPT_SV2"
run_combo "dn121-mv2" "$CKPT_DN121" "$CKPT_MV2"
run_combo "dn121-sv2" "$CKPT_DN121" "$CKPT_SV2"
run_combo "mv2-sv2"   "$CKPT_MV2"   "$CKPT_SV2"

# --- Triples (4) ---
run_combo "r18-dn121-mv2" "$CKPT_R18" "$CKPT_DN121" "$CKPT_MV2"
run_combo "r18-dn121-sv2" "$CKPT_R18" "$CKPT_DN121" "$CKPT_SV2"
run_combo "r18-mv2-sv2"   "$CKPT_R18" "$CKPT_MV2"   "$CKPT_SV2"
run_combo "dn121-mv2-sv2" "$CKPT_DN121" "$CKPT_MV2"  "$CKPT_SV2"

# # --- All four (1) ---
# run_combo "r18-dn121-mv2-sv2" "$CKPT_R18" "$CKPT_DN121" "$CKPT_MV2" "$CKPT_SV2"

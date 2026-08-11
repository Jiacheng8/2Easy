#!/bin/bash
# global-online-bn-coverage-0.6-ensemble-fix-r18-ipc1-patches.sh
# Same as global-online-bn-coverage-0.6-ensemble-fix-r18.sh but sweeps over
# different patch initializations for IPC=1.
# Each run uses a single patch: --ipc-start i --ipc-end i+1

set -e
export CUDA_VISIBLE_DEVICES=5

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
MODEL=ResNet18
DATASET=cifar100

# Patch range to sweep: patch indices 0,1,2,...,PATCH_END-1
PATCH_END=${1:-1}   # pass as first argument, default 10

CKPT_RESNET18=$Main_Data_Path/pretrained_models/cifar100/resnet18_e50_rc/snapshots/ResNet18_ep0050.pth
CKPT_DENSENET121=$Main_Data_Path/pretrained_models/cifar100/densenet121_e50_rc/snapshots/DenseNet121_ep0050.pth
CKPT_MOBILENETV2=$Main_Data_Path/pretrained_models/cifar100/mobilenetv2_e50_rc/snapshots/MobileNetV2_ep0050.pth
CKPT_SHUFFLENETV2=$Main_Data_Path/pretrained_models/cifar100/shufflenetv2_e50_rc/snapshots/ShuffleNetV2_ep0050.pth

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

SYN_BASE=$Main_Data_Path/generated_data/syn_data/$DATASET
VAL_OUTPUT=$Main_Data_Path/generated_data/validate_output

mkdir -p "$SCRIPT_DIR/logs"

# ---------------------------------------------------------------------------
# Sweep over patch indices
# ---------------------------------------------------------------------------
for (( i=0; i<PATCH_END; i++ )); do
    IPC_START=$i
    IPC_END=$(( i + 1 ))

    EXP_NAME="ours-ensemble_ipc${IPC}_patch${i}"
    SYN_DATA=$SYN_BASE/$EXP_NAME
    FKD_PATH=$Main_Data_Path/generated_data/new_labels/$DATASET/$EXP_NAME
    FKD_ACTUAL=${FKD_PATH}_bs16_ipc${IPC}

    echo "========================================================"
    echo "  Patch $i  (ipc-start=$IPC_START  ipc-end=$IPC_END)"
    echo "  exp=$EXP_NAME"
    echo "========================================================"

    # -----------------------------------------------------------------------
    # Step 1: Recover
    # -----------------------------------------------------------------------
    echo "--- Step 1: Recovery ---"
    # python -u "$RECOVER_DIR/recover_adapt-need.py" \
    #     --exp-name                  "$EXP_NAME" \
    #     --dataset-name              $DATASET \
    #     --teacher-model-list \
    #         "${GLOBAL_CKPT[@]}" \
    #     --pretrained-model-type     offline \
    #     --alpha                     0.5 \
    #     --scale-min                 0.08 \
    #     --input-size-lis            32 32 32 32 \
    #     --optimization-budgets      500 500 500 500 \
    #     --apply-data-augmentation \
    #     --batch-size                $bs \
    #     --lr                        0.25 \
    #     --r-bn                      0.01 \
    #     --bn-skip-ratio-start       0 \
    #     --bn-skip-ratio-end         0.6 \
    #     --bn-score-type             "$BN_SCORE_TYPE" \
    #     --bn-selection-mode         "$BN_SELECTION_MODE" \
    #     --bn-selection-coverage \
    #         "${BN_SELECTION_COVERAGE[@]}" \
    #     --bn-score-interval 5 \
    #     --bn-selection-min-layers   "$BN_SELECTION_MIN_LAYERS" \
    #     --syn-data-path             $SYN_BASE \
    #     --patch-dir                 $patch_dir/$DATASET \
    #     --store-best-images \
    #     --ipc-start                 $IPC_START \
    #     --ipc-end                   $IPC_END \
    #     --initialisation-method     Patches \
    #     --patch-diff                medium \
    #     2>&1 | tee "$SCRIPT_DIR/logs/${EXP_NAME}_recover.log"

    # # -----------------------------------------------------------------------
    # # Step 2: Relabel
    # # -----------------------------------------------------------------------
    # echo "--- Step 2: Relabeling ---"
    # python -u "$RELABEL_DIR/relabel.py" \
    #     --syn-data-path      "$SYN_DATA" \
    #     --multi-model \
    #     --model-choice \
    #         "${GLOBAL_CKPT[@]}" \
    #     --fkd-path           "$FKD_PATH" \
    #     --dataset-name       $DATASET \
    #     --epochs             1000 \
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
    # Step 3: Validate – sweep over (lr, eta) post-training settings
    # -----------------------------------------------------------------------
    echo "--- Step 3: Validate ---"
    mkdir -p "$VAL_OUTPUT"
    LR_ETA_PAIRS=("0.0001 2" "0.001 2" "0.001 1")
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
            --epochs             1000 \
            --dataset-name       $DATASET \
            --gradient-accumulation-steps 1 \
            --mix-type           cutmix \
            --cos \
            --simple \
            -j                   4 \
            -T                   20 \
            --adamw-lr           $LR \
            --eta                $ETA \
            --val-dir            $val_dir \
            --wandb \
            --wandb-project      cifar100 \
            --wandb-entity       FADRM \
            2>&1 | tee "$SCRIPT_DIR/logs/${VAL_EXP_NAME}_validate.log"
        echo "  [Done] model=$MODEL lr=$LR eta=$ETA"
    done

    echo "[Done] $EXP_NAME"
done

echo "========================================================"
echo "  All patches finished (0 to $((PATCH_END-1)))"
echo "========================================================"

#!/bin/bash
set -e
export CUDA_VISIBLE_DEVICES=4

# bash /home/jiacheng/RHBN/squeeze/scripts/tiny-imagenet/train_all_rc_e20.sh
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
IPC=1
DATASET=tiny_imagenet

CKPT_RESNET18=$Main_Data_Path/pretrained_models/tiny_imagenet/resnet18_e20_rc/snapshots/ResNet18_ep0020.pth
CKPT_DENSENET121=$Main_Data_Path/pretrained_models/tiny_imagenet/densenet121_e20_rc/snapshots/DenseNet121_ep0020.pth
CKPT_MOBILENETV2=$Main_Data_Path/pretrained_models/tiny_imagenet/mobilenetv2_e20_rc/snapshots/MobileNetV2_ep0020.pth
CKPT_SHUFFLENETV2=$Main_Data_Path/pretrained_models/tiny_imagenet/shufflenetv2_e20_rc/snapshots/ShuffleNetV2_ep0020.pth
# CKPT_RESNET18=/data/hulk/jiacheng/Information_vanishing_solution/pretrained_models/tiny_imagenet_pretrained_models/ResNet18.pth
# CKPT_DENSENET121=/data/hulk/jiacheng/Information_vanishing_solution/pretrained_models/tiny_imagenet_pretrained_models/Densenet121.pth
# CKPT_MOBILENETV2=/data/hulk/jiacheng/Information_vanishing_solution/pretrained_models/tiny_imagenet_pretrained_models/MobileNetV2.pth
# CKPT_SHUFFLENETV2=/data/hulk/jiacheng/Information_vanishing_solution/pretrained_models/tiny_imagenet_pretrained_models/ShuffleNetV2_0_5.pth

GLOBAL_CKPT=(
    "$CKPT_RESNET18"
    # "$CKPT_DENSENET121"
    "$CKPT_MOBILENETV2"
    "$CKPT_SHUFFLENETV2"
)

BN_SCORE_TYPE=mismatch_only
BN_SELECTION_MODE=coverage
BN_SELECTION_COVERAGE=(
    0.5  # ResNet18
    # 0.5  # DenseNet121
    0.5  # MobileNetV2
    0.5  # ShuffleNetV2
)
BN_SELECTION_MIN_LAYERS=1

SYN_BASE=$Main_Data_Path/generated_data/syn_data/$DATASET
VAL_OUTPUT=$Main_Data_Path/generated_data/validate_output

mkdir -p "$SCRIPT_DIR/logs"

EXP_NAME="ours-ensemble_ours-r18-sv2-mbv2_ipc${IPC}"
SYN_DATA=$SYN_BASE/$EXP_NAME
FKD_PATH=$Main_Data_Path/generated_data/new_labels/$DATASET/$EXP_NAME
FKD_ACTUAL=${FKD_PATH}_bs16_ipc${IPC}

echo "========================================================"
echo "  exp=$EXP_NAME"
echo "========================================================"

# ---------------------------------------------------------------------------
# Step 1: Recover
# ---------------------------------------------------------------------------
echo "--- Step 1: Recovery ---"
# python -u "$RECOVER_DIR/recover_adapt-need.py" \
#     --exp-name                  "$EXP_NAME" \
#     --dataset-name              $DATASET \
#     --teacher-model-list \
#         "${GLOBAL_CKPT[@]}" \
#     --pretrained-model-type     offline \
#     --alpha                     0.5 \
#     --scale-min                 0.2 \
#     --input-size-lis            64 64 64 64 \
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
#     --bn-score-interval         5 \
#     --bn-selection-min-layers   "$BN_SELECTION_MIN_LAYERS" \
#     --syn-data-path             $SYN_BASE \
#     --patch-dir                 $patch_dir/$DATASET \
#     --store-best-images \
#     --ipc-start                 0 \
#     --ipc-end                   $IPC \
#     --initialisation-method     Patches \
#     --patch-diff                medium \
#     2>&1 | tee "$SCRIPT_DIR/logs/${EXP_NAME}_recover.log"

# # ---------------------------------------------------------------------------
# # Step 2: Relabel
# # ---------------------------------------------------------------------------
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

# ---------------------------------------------------------------------------
# Step 3: Validate
# ---------------------------------------------------------------------------
echo "--- Step 3: Validate ---"
mkdir -p "$VAL_OUTPUT"

for MODEL in ResNet101; do
    VAL_EXP_NAME="${EXP_NAME}_${MODEL}"
    echo "  -- Validating model=$MODEL --"
    python -u "$VALIDATE_DIR/train_fkd.py" \
        --model              $MODEL \
        --ipc                $IPC \
        --simple \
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

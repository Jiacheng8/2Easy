#!/bin/bash
# global_adapt-ensemble.sh — recover_adapt with adaptive random BN layer sampling
# Ensemble of 4 online models: ResNet18, DenseNet121, MobileNetV2, ShuffleNetV2
#
# Key settings:
#   bn-sample-ratio   0.6   (randomly sample 60% of BN layers per iteration)
#   bn-skip-ratio     0~0.6 (BN loss disabled in first 60% of iterations)
#   alpha             0.5
#   r-bn              0.01

set -e
export CUDA_VISIBLE_DEVICES=3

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
MODEL=ResNet18
DATASET=imagenet1k

GLOBAL_CKPT=(
    ResNet18
    Densenet121
    MobileNetV2
    ShuffleNetV2
)

BN_SAMPLE_RATIO=0.6

EXP_NAME="global-adapt-ensemble_s${BN_SAMPLE_RATIO}_ipc${IPC}"

SYN_BASE=$Main_Data_Path/generated_data/syn_data/$DATASET
SYN_DATA=$SYN_BASE/$EXP_NAME
FKD_PATH=$Main_Data_Path/generated_data/new_labels/$DATASET/$EXP_NAME
FKD_ACTUAL=${FKD_PATH}_bs${bs}_ipc${IPC}
VAL_OUTPUT=$Main_Data_Path/generated_data/validate_output

mkdir -p "$SCRIPT_DIR/logs"
echo "========================================================"
echo "  global_adapt-ensemble imagenet1k  (adaptive random BN sampling)"
echo "  models: ResNet18 Densenet121 MobileNetV2 ShuffleNetV2 (online)"
echo "  bn-sample-ratio=$BN_SAMPLE_RATIO  bn-skip=0~0.6"
echo "  alpha=0.5  r-bn=0.01  exp=$EXP_NAME"
echo "========================================================"

# ---------------------------------------------------------------------------
# Step 1: Recover
# ---------------------------------------------------------------------------
echo "========================================================"
echo "  Step 1: Recovery  exp=$EXP_NAME"
echo "========================================================"
# python -u "$RECOVER_DIR/recover_adapt.py" \
#     --exp-name               "$EXP_NAME" \
#     --dataset-name           $DATASET \
#     --teacher-model-list     "${GLOBAL_CKPT[@]}" \
#     --pretrained-model-type  online \
#     --alpha                  0.5 \
#     --scale-min              0.08 \
#     --input-size-lis         224 224 224 224 \
#     --optimization-budgets   500 500 500 500 \
#     --apply-data-augmentation \
#     --batch-size             $bs \
#     --seed 42 \
#     --lr                     0.25 \
#     --r-bn                   0.01 \
#     --bn-skip-ratio-start    0 \
#     --bn-skip-ratio-end      0.6 \
#     --bn-sample-ratio        $BN_SAMPLE_RATIO \
#     --syn-data-path          $SYN_BASE \
#     --patch-dir              $patch_dir/$DATASET \
#     --store-best-images \
#     --ipc-start              0 \
#     --ipc-end                $IPC \
#     --initialisation-method  Patches \
#     --patch-diff             medium \
#     2>&1 | tee "$SCRIPT_DIR/logs/${EXP_NAME}_recover.log"

# ---------------------------------------------------------------------------
# Step 2: Relabel
# ---------------------------------------------------------------------------
echo "========================================================"
echo "  Step 2: Relabeling  exp=$EXP_NAME"
echo "========================================================"
python -u "$RELABEL_DIR/relabel.py" \
    --syn-data-path      "$SYN_DATA" \
    --multi-model \
    --model-choice       "${GLOBAL_CKPT[@]}" \
    --online \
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
    -b                   $bs \
    -j                   10 \
    2>&1 | tee "$SCRIPT_DIR/logs/${EXP_NAME}_relabel.log"

# ---------------------------------------------------------------------------
# Step 3: Validate
# ---------------------------------------------------------------------------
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
    --batch-size         $bs \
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
    2>&1 | tee "$SCRIPT_DIR/logs/${EXP_NAME}_validate.log"

echo "[Done] $EXP_NAME"

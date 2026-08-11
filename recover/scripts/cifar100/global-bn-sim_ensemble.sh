#!/bin/bash
# global-bn-sim_ensemble.sh — BN output similarity pruning + recover_global for cifar100
# Ensemble of 4 models: ResNet18, DenseNet121, MobileNetV2, ShuffleNetV2
#
# Key settings:
#   keep-ratio          0.6
#   selection-method    cluster  (greedy fallback if scipy missing)
#   grouping            auto     (stage-wise: layer1/2/3/4)
#   alpha               0.5
#   r-bn                0.01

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

KEEP_RATIO=0.6
GROUPING=auto
SELECTION_METHOD=cluster
SIM_THRESHOLD=0.85

EXP_NAME="global-bn-sim-ensemble_ipc${IPC}"

SYN_BASE=$Main_Data_Path/generated_data/syn_data/$DATASET
SYN_DATA=$SYN_BASE/$EXP_NAME
FKD_PATH=$Main_Data_Path/generated_data/new_labels/$DATASET/$EXP_NAME
FKD_ACTUAL=${FKD_PATH}_bs16_ipc${IPC}
VAL_OUTPUT=$Main_Data_Path/generated_data/validate_output

# analyze_bn_output_similarity.py saves one JSON per model when
# --global-model-list is used:
#   logs/${EXP_NAME}_bn_config_ResNet18.json
#   logs/${EXP_NAME}_bn_config_DenseNet121.json  ...
BN_CONFIG_PREFIX="$SCRIPT_DIR/logs/${EXP_NAME}_bn_config.json"
BN_CONFIG_RESNET18="$SCRIPT_DIR/logs/${EXP_NAME}_bn_config_ResNet18.json"
BN_CONFIG_DENSENET121="$SCRIPT_DIR/logs/${EXP_NAME}_bn_config_DenseNet121.json"
BN_CONFIG_MOBILENETV2="$SCRIPT_DIR/logs/${EXP_NAME}_bn_config_MobileNetV2.json"
BN_CONFIG_SHUFFLENETV2="$SCRIPT_DIR/logs/${EXP_NAME}_bn_config_ShuffleNetV2.json"

mkdir -p "$SCRIPT_DIR/logs"
echo "========================================================"
echo "  global-bn-sim-ensemble cifar100  (output similarity pruning)"
echo "  keep-ratio=$KEEP_RATIO  grouping=$GROUPING  method=$SELECTION_METHOD"
echo "  alpha=0.5  r-bn=0.01  exp=$EXP_NAME"
echo "========================================================"

# ---------------------------------------------------------------------------
# Step 0: BN output similarity analysis (one config per model)
# ---------------------------------------------------------------------------
echo "========================================================"
echo "  Step 0: BN output similarity analysis  exp=$EXP_NAME"
echo "========================================================"
python -u "$RECOVER_DIR/analyze_bn_output_similarity.py" \
    --dataset-name          $DATASET \
    --global-model-list     ResNet18 DenseNet121 MobileNetV2 ShuffleNetV2 \
    --global-model-path-list \
        $CKPT_RESNET18 \
        $CKPT_DENSENET121 \
        $CKPT_MOBILENETV2 \
        $CKPT_SHUFFLENETV2 \
    --input-size-lis        32 32 32 32 \
    --patch-dir             $patch_dir/$DATASET \
    --patch-diff            medium \
    --keep-ratio            $KEEP_RATIO \
    --grouping              $GROUPING \
    --selection-method      $SELECTION_METHOD \
    --similarity-threshold  $SIM_THRESHOLD \
    --n-samples             5000 \
    --batch-size            8 \
    --output                "$BN_CONFIG_PREFIX" \
    2>&1 | tee "$SCRIPT_DIR/logs/${EXP_NAME}_bn_analysis.log"

echo "[Step 0 done] BN configs saved with prefix $BN_CONFIG_PREFIX"

# ---------------------------------------------------------------------------
# Step 1: Recover
# ---------------------------------------------------------------------------
echo "========================================================"
echo "  Step 1: Recovery  exp=$EXP_NAME"
echo "========================================================"
python -u "$RECOVER_DIR/recover_global.py" \
    --exp-name               "$EXP_NAME" \
    --dataset-name           $DATASET \
    --teacher-model-list \
        "${GLOBAL_CKPT[@]}" \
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
    --syn-data-path          $SYN_BASE \
    --patch-dir              $patch_dir/$DATASET \
    --store-best-images \
    --ipc-start              0 \
    --ipc-end                $IPC \
    --initialisation-method  Patches \
    --patch-diff             medium \
    --bn-pruning-config \
        "$BN_CONFIG_RESNET18" \
        "$BN_CONFIG_DENSENET121" \
        "$BN_CONFIG_MOBILENETV2" \
        "$BN_CONFIG_SHUFFLENETV2" \
    2>&1 | tee "$SCRIPT_DIR/logs/${EXP_NAME}_recover.log"

# ---------------------------------------------------------------------------
# Step 2: Relabel
# ---------------------------------------------------------------------------
echo "========================================================"
echo "  Step 2: Relabeling  exp=$EXP_NAME"
echo "========================================================"
python -u "$RELABEL_DIR/relabel.py" \
    --syn-data-path      "$SYN_DATA" \
    --multi-model \
    --model-choice \
        "${GLOBAL_CKPT[@]}" \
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

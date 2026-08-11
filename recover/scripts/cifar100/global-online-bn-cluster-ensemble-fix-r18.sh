#!/bin/bash
# global-online-bn-cluster-ensemble-fix-r18.sh
# Cluster-based BN layer selection for cifar100
# Ensemble of multiple teachers, while skip-BN phase is fixed to ResNet18.
#
# Key settings:
#   bn selection mode       greedy sequential clusters from summary files
#   representative score    mismatch_only within each multi-layer cluster
#   CE/skip-BN teacher      fixed to ResNet18

set -e
export CUDA_VISIBLE_DEVICES=0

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

BN_CLUSTER_CONFIG=(
    "$RECOVER_DIR/scripts/cifar100/logs/bn_redundancy_ipc10/ResNet18/bn_grad_similarity_summary.txt"
    "$RECOVER_DIR/scripts/cifar100/logs/bn_redundancy_ipc10/DenseNet121/bn_grad_similarity_summary.txt"
    "$RECOVER_DIR/scripts/cifar100/logs/bn_redundancy_ipc10/MobileNetV2/bn_grad_similarity_summary.txt"
    "$RECOVER_DIR/scripts/cifar100/logs/bn_redundancy_ipc10/ShuffleNetV2/bn_grad_similarity_summary.txt"
)

EXP_NAME="global-online-bn-cluster-ensemble-fix-r18_ipc${IPC}"

SYN_BASE=$Main_Data_Path/generated_data/syn_data/$DATASET
SYN_DATA=$SYN_BASE/$EXP_NAME
FKD_PATH=$Main_Data_Path/generated_data/new_labels/$DATASET/$EXP_NAME
FKD_ACTUAL=${FKD_PATH}_bs16_ipc${IPC}
VAL_OUTPUT=$Main_Data_Path/generated_data/validate_output

mkdir -p "$SCRIPT_DIR/logs"
echo "========================================================"
echo "  online BN cluster ensemble cifar100"
echo "  cluster configs=${BN_CLUSTER_CONFIG[*]}"
echo "  alpha=0.5  r-bn=0.01  exp=$EXP_NAME"
echo "  skip-BN teacher fixed to ResNet18"
echo "========================================================"

# ---------------------------------------------------------------------------
# Step 1: Recover
# ---------------------------------------------------------------------------
echo "========================================================"
echo "  Step 1: Recovery  exp=$EXP_NAME"
echo "========================================================"
python -u "$RECOVER_DIR/recover_cluster.py" \
    --exp-name                  "$EXP_NAME" \
    --dataset-name              $DATASET \
    --teacher-model-list \
        "${GLOBAL_CKPT[@]}" \
    --bn-cluster-config \
        "${BN_CLUSTER_CONFIG[@]}" \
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
    --bn-skip-ratio-end         0.6 \
    --syn-data-path             $SYN_BASE \
    --patch-dir                 $patch_dir/$DATASET \
    --store-best-images \
    --ipc-start                 0 \
    --ipc-end                   $IPC \
    --initialisation-method     Patches \
    --patch-diff                medium \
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

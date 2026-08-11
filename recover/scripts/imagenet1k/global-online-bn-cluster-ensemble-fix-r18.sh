#!/bin/bash
# global-online-bn-cluster-ensemble-fix-r18.sh
# Cluster-based BN layer selection for imagenet1k
# Ensemble of multiple teachers, while skip-BN phase is fixed to ResNet18.
#
# Key settings:
#   bn selection mode       greedy sequential clusters from summary files
#   representative score    mismatch_only within each multi-layer cluster
#   CE/skip-BN teacher      fixed to ResNet18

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
BN_REDUNDANCY_SCRIPT="$SCRIPT_DIR/bn-redundancy_ensemble.sh"

source "$SCRIPT_DIR/constants.sh"
source "$FADRM_DIR/config.sh"

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
IPC=10
MODEL=ResNet18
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

BN_CLUSTER_CONFIG=(
    "$RECOVER_DIR/scripts/imagenet1k/logs/bn_redundancy_ipc${IPC}/ResNet18/bn_grad_similarity_summary.txt"
    "$RECOVER_DIR/scripts/imagenet1k/logs/bn_redundancy_ipc${IPC}/Densenet121/bn_grad_similarity_summary.txt"
    "$RECOVER_DIR/scripts/imagenet1k/logs/bn_redundancy_ipc${IPC}/MobileNetV2/bn_grad_similarity_summary.txt"
    "$RECOVER_DIR/scripts/imagenet1k/logs/bn_redundancy_ipc${IPC}/ShuffleNetV2/bn_grad_similarity_summary.txt"
)

EXP_NAME="global-online-bn-cluster-ensemble-fix-r18_ipc${IPC}"

SYN_BASE=$Main_Data_Path/generated_data/syn_data/$DATASET
SYN_DATA=$SYN_BASE/$EXP_NAME
FKD_PATH=$Main_Data_Path/generated_data/new_labels/$DATASET/$EXP_NAME
FKD_ACTUAL=${FKD_PATH}_bs16_ipc${IPC}
VAL_OUTPUT=$Main_Data_Path/generated_data/validate_output

mkdir -p "$SCRIPT_DIR/logs"
echo "========================================================"
echo "  online BN cluster ensemble imagenet1k"
echo "  cluster configs=${BN_CLUSTER_CONFIG[*]}"
echo "  alpha=0.5  r-bn=0.01  exp=$EXP_NAME"
echo "  skip-BN teacher fixed to ResNet18"
echo "========================================================"

# if [ ! -f "$CKPT_DENSENET121" ]; then
#     echo "Waiting for DenseNet121 checkpoint: $CKPT_DENSENET121"
#     while [ ! -f "$CKPT_DENSENET121" ]; do
#         sleep 300
#     done
#     echo "Detected DenseNet121 checkpoint: $CKPT_DENSENET121"
# fi

# echo "========================================================"
# echo "  Pre-step: BN redundancy analysis"
# echo "  script=$BN_REDUNDANCY_SCRIPT"
# echo "========================================================"
# bash "$BN_REDUNDANCY_SCRIPT"

# for config_path in "${BN_CLUSTER_CONFIG[@]}"; do
#     if [ ! -f "$config_path" ]; then
#         echo "Waiting for BN cluster summary: $config_path"
#         while [ ! -f "$config_path" ]; do
#             sleep 300
#         done
#         echo "Detected BN cluster summary: $config_path"
#     fi
# done

# # ---------------------------------------------------------------------------
# # Step 1: Recover
# # ---------------------------------------------------------------------------
# echo "========================================================"
# echo "  Step 1: Recovery  exp=$EXP_NAME"
# echo "========================================================"
# python -u "$RECOVER_DIR/recover_cluster.py" \
#     --exp-name                  "$EXP_NAME" \
#     --dataset-name              $DATASET \
#     --teacher-model-list \
#         "${GLOBAL_CKPT[@]}" \
#     --bn-cluster-config \
#         "${BN_CLUSTER_CONFIG[@]}" \
#     --pretrained-model-type     offline \
#     --alpha                     0.5 \
#     --scale-min                 0.08 \
#     --input-size-lis            224 224 224 224 \
#     --optimization-budgets      500 500 500 500 \
#     --apply-data-augmentation \
#     --batch-size                $bs \
#     --lr                        0.25 \
#     --r-bn                      0.01 \
#     --bn-skip-ratio-start       0 \
#     --bn-skip-ratio-end         0.6 \
#     --syn-data-path             $SYN_BASE \
#     --patch-dir                 $patch_dir/$DATASET \
#     --store-best-images \
#     --ipc-start                 0 \
#     --ipc-end                   $IPC \
#     --initialisation-method     Patches \
#     --patch-diff                medium \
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
    --model-choice \
        "${GLOBAL_CKPT[@]}" \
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
    -j                   10 \
    -T                   20 \
    --val-dir            $val_dir/$DATASET \
    --wandb \
    --wandb-project      $DATASET \
    --wandb-entity       FADRM \
    2>&1 | tee "$SCRIPT_DIR/logs/${EXP_NAME}_validate.log"

echo "[Done] $EXP_NAME"

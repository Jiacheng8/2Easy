#!/bin/bash
export CUDA_VISIBLE_DEVICES=5
# =========================
# Config
# =========================
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECOVER_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"
FADRM_DIR="$(dirname "$RECOVER_DIR")"
RELABEL_DIR="$FADRM_DIR/relabel"
VALIDATE_DIR="$FADRM_DIR/validate"

source "$SCRIPT_DIR/constants.sh"

DATASET="cifar100"
MODEL="ResNet18"
CKPT="$Main_Data_Path/pretrained_models/cifar100/resnet18_e50_rc/snapshots/ResNet18_ep0050.pth"

INPUT_SIZE=32

# calibration
PATCH_DIR="$patch_dir/$DATASET"   # 如果不用就设为 ""
PATCH_DIFF="medium"

N_SAMPLES=5000
BATCH_SIZE=8

KEEP_RATIO=0.4

OUTPUT="bn_loss_redundancy.json"

# =========================
# Device
# =========================

export CUDA_VISIBLE_DEVICES=5

# =========================
# Run
# =========================

echo "Running BN loss redundancy analysis..."

if [ -z "$PATCH_DIR" ]; then
    echo "Using Gaussian noise calibration"
    python analyze_bn_ce_align.py \
        --dataset-name $DATASET \
        --global-model $MODEL \
        --global-model-path $CKPT \
        --input-size-lis $INPUT_SIZE \
        --keep-ratio $KEEP_RATIO \
        --n-samples $N_SAMPLES \
        --batch-size $BATCH_SIZE \
        --output $OUTPUT
else
    echo "Using real images from $PATCH_DIR"
    python analyze_bn_ce_align.py \
        --dataset-name $DATASET \
        --global-model $MODEL \
        --global-model-path $CKPT \
        --input-size-lis $INPUT_SIZE \
        --patch-dir $PATCH_DIR \
        --patch-diff $PATCH_DIFF \
        --keep-ratio $KEEP_RATIO \
        --n-samples $N_SAMPLES \
        --batch-size $BATCH_SIZE \
        --output $OUTPUT
fi

echo "Done."
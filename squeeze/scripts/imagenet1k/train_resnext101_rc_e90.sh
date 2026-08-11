#!/bin/bash
# Train ResNeXt-101 (32x8d) on ImageNet-1k with RandomCrop augmentation, 90 epochs.
# Snapshots saved at epochs: 10 20 30 40 50 60 70 80 90
#
# Usage:
#   bash squeeze/scripts/imagenet1k/train_resnext101_rc_e90.sh

export CUDA_VISIBLE_DEVICES=0
NUM_GPUS=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SQUEEZE_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"

CONFIG=$SQUEEZE_DIR/configs/imagenet1k_resnext101_e90_randomcrop.yml

mkdir -p "$SCRIPT_DIR/logs"

LOG_NAME="resnext101_e90_rc_$(date +%Y%m%d_%H%M%S)"

echo "================================================"
echo "  Training: ResNeXt-101-32x8d | ImageNet-1k | RandomCrop"
echo "  Epochs  : 90"
echo "  GPUs    : $NUM_GPUS"
echo "  Config  : $CONFIG"
echo "  Log     : $SCRIPT_DIR/logs/$LOG_NAME.log"
echo "================================================"

torchrun \
    --nproc_per_node="$NUM_GPUS" \
    --master_port=29502 \
    "$SQUEEZE_DIR/train_multi_gpu.py" \
    --config "$CONFIG" \
    --snapshot-epochs 10 20 30 40 50 60 70 80 90 \
    > "$SCRIPT_DIR/logs/$LOG_NAME.log" 2>&1

echo "Done. Log saved to $SCRIPT_DIR/logs/$LOG_NAME.log"

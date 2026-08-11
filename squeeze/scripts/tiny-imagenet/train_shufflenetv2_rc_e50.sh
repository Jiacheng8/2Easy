#!/bin/bash
export CUDA_VISIBLE_DEVICES=0
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SQUEEZE_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"

CONFIG=$SQUEEZE_DIR/configs/tiny_imagenet_shufflenetv2_e50_randomcrop.yml

mkdir -p $SCRIPT_DIR/logs

LOG_NAME="shufflenetv2_e50_rc_$(date +%Y%m%d_%H%M%S)"

echo "Starting training: ShuffleNetV2 e50 (RandomCrop)"
echo "Config: $CONFIG"
echo "Log: $SCRIPT_DIR/logs/$LOG_NAME.log"

python $SQUEEZE_DIR/train.py \
    --config $CONFIG \
    --num-snapshots 2 \
    > $SCRIPT_DIR/logs/$LOG_NAME.log 2>&1

echo "Done."

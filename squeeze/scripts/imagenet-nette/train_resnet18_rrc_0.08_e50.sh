#!/bin/bash
export CUDA_VISIBLE_DEVICES=1
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SQUEEZE_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"

CONFIG=$SQUEEZE_DIR/configs/imagenet_nette_resnet18_e5_rrc0.08.yml

mkdir -p $SCRIPT_DIR/logs

LOG_NAME="resnet18_e5_rrc0.08_$(date +%Y%m%d_%H%M%S)"

echo "Starting training: ResNet18 e5 (RRC min_scale=0.08)"
echo "Config: $CONFIG"
echo "Log: $SCRIPT_DIR/logs/$LOG_NAME.log"

python $SQUEEZE_DIR/train.py \
    --config $CONFIG \
    --num-snapshots 4 \
    > $SCRIPT_DIR/logs/$LOG_NAME.log 2>&1

echo "Done."

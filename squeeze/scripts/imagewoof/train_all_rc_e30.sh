#!/bin/bash
export CUDA_VISIBLE_DEVICES=1
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SQUEEZE_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"

mkdir -p $SCRIPT_DIR/logs

MODELS=(
    # "resnet18     imagewoof_resnet18_e30_randomcrop.yml"
    # "mobilenetv2  imagewoof_mobilenetv2_e30_randomcrop.yml"
    # "shufflenetv2 imagewoof_shufflenetv2_e30_randomcrop.yml"
    "densenet121  imagewoof_densenet121_e30_randomcrop.yml"
)

for entry in "${MODELS[@]}"; do
    NAME=$(echo $entry | awk '{print $1}')
    CONFIG=$SQUEEZE_DIR/configs/$(echo $entry | awk '{print $2}')
    LOG_NAME="${NAME}_e30_rc_$(date +%Y%m%d_%H%M%S)"

    echo "========================================================"
    echo "  Starting training: $NAME e30"
    echo "  Config: $CONFIG"
    echo "  Log: $SCRIPT_DIR/logs/$LOG_NAME.log"
    echo "========================================================"

    python $SQUEEZE_DIR/train.py \
        --config $CONFIG \
        --num-snapshots 2 \
        > $SCRIPT_DIR/logs/$LOG_NAME.log 2>&1

    echo "Done: $NAME"
done

echo "All models finished."

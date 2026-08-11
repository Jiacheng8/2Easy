#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SQUEEZE_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"

mkdir -p $SCRIPT_DIR/logs

MODELS=(
    "densenet121  imagewoof_densenet121_e100_randomcrop.yml"
    "resnet18     imagewoof_resnet18_e100_randomcrop.yml"
    "mobilenetv2  imagewoof_mobilenetv2_e100_randomcrop.yml"
    "shufflenetv2 imagewoof_shufflenetv2_e100_randomcrop.yml"
)

for entry in "${MODELS[@]}"; do
    NAME=$(echo $entry | awk '{print $1}')
    CONFIG=$SQUEEZE_DIR/configs/$(echo $entry | awk '{print $2}')
    LOG_NAME="${NAME}_e100_rc_$(date +%Y%m%d_%H%M%S)"

    echo "========================================================"
    echo "  Starting training: $NAME e100"
    echo "  Config: $CONFIG"
    echo "  Log: $SCRIPT_DIR/logs/$LOG_NAME.log"
    echo "========================================================"

    python $SQUEEZE_DIR/train.py \
        --config $CONFIG \
        --snapshot-epochs 10 20 30 40 50 60 70 80 90 100 \
        > $SCRIPT_DIR/logs/$LOG_NAME.log 2>&1

    echo "Done: $NAME"
done

echo "All models finished."

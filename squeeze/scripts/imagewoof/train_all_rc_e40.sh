#!/bin/bash
export CUDA_VISIBLE_DEVICES=0,1,2,3
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SQUEEZE_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"

mkdir -p $SCRIPT_DIR/logs

MODELS=(
    "resnet18     imagewoof_resnet18_e300_randomcrop.yml"
    "mobilenetv2  imagewoof_mobilenetv2_e300_randomcrop.yml"
    "shufflenetv2 imagewoof_shufflenetv2_e300_randomcrop.yml"
    "densenet121  imagewoof_densenet121_e300_randomcrop.yml"
)

for entry in "${MODELS[@]}"; do
    NAME=$(echo $entry | awk '{print $1}')
    CONFIG=$SQUEEZE_DIR/configs/$(echo $entry | awk '{print $2}')
    LOG_NAME="${NAME}_e300_rc_$(date +%Y%m%d_%H%M%S)"

    echo "========================================================"
    echo "  Starting training: $NAME e300"
    echo "  Config: $CONFIG"
    echo "  Log: $SCRIPT_DIR/logs/$LOG_NAME.log"
    echo "========================================================"

    torchrun --nproc_per_node=4 --master_port=29500 $SQUEEZE_DIR/train_multi_gpu.py \
        --config $CONFIG \
        --snapshot-epochs 30 40 50 100 200 300 \
        > $SCRIPT_DIR/logs/$LOG_NAME.log 2>&1

    echo "Done: $NAME"
done

echo "All models finished."

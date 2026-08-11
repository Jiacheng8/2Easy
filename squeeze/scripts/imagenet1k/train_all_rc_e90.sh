#!/bin/bash
# Train MobileNetV2 / ShuffleNetV2 / DenseNet121 on ImageNet-1k
# RandomCrop augmentation, 90 epochs, sequential.
#
# Usage:
#   bash squeeze/scripts/imagenet1k/train_all_rc_e90.sh

export CUDA_VISIBLE_DEVICES=1,2,3,4
NUM_GPUS=4

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SQUEEZE_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"

mkdir -p "$SCRIPT_DIR/logs"

MODELS=(
    "mobilenetv2  imagenet1k_mobilenetv2_e90_randomcrop.yml"
    "shufflenetv2 imagenet1k_shufflenetv2_e90_randomcrop.yml"
    "densenet121  imagenet1k_densenet121_e90_randomcrop.yml"
)

for entry in "${MODELS[@]}"; do
    NAME=$(echo $entry | awk '{print $1}')
    CONFIG=$SQUEEZE_DIR/configs/$(echo $entry | awk '{print $2}')
    LOG_NAME="${NAME}_e90_rc_$(date +%Y%m%d_%H%M%S)"

    echo "========================================================"
    echo "  Training: $NAME | ImageNet-1k | RandomCrop"
    echo "  Epochs  : 90"
    echo "  GPUs    : $NUM_GPUS"
    echo "  Config  : $CONFIG"
    echo "  Log     : $SCRIPT_DIR/logs/$LOG_NAME.log"
    echo "========================================================"

    torchrun \
        --nproc_per_node="$NUM_GPUS" \
        --master_port=29500 \
        "$SQUEEZE_DIR/train_multi_gpu.py" \
        --config "$CONFIG" \
        --snapshot-epochs 10 20 30 40 50 60 70 80 90 \
        > "$SCRIPT_DIR/logs/$LOG_NAME.log" 2>&1

    echo "Done: $NAME"
done

echo "All models finished."

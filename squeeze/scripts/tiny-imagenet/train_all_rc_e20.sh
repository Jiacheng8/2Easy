#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SQUEEZE_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"

mkdir -p $SCRIPT_DIR/logs

# GPUs to use — one job per card, next batch starts after all finish
GPUS=(0 3 4)

MODELS=(
    "resnet18     tiny_imagenet_resnet18_e20_randomcrop.yml"
    "mobilenetv2  tiny_imagenet_mobilenetv2_e20_randomcrop.yml"
    "shufflenetv2 tiny_imagenet_shufflenetv2_e20_randomcrop.yml"
)

N_GPUS=${#GPUS[@]}
N_MODELS=${#MODELS[@]}
i=0

while [ $i -lt $N_MODELS ]; do
    PIDS=()

    for ((g=0; g<N_GPUS && i<N_MODELS; g++, i++)); do
        GPU=${GPUS[$g]}
        entry="${MODELS[$i]}"
        NAME=$(echo $entry   | awk '{print $1}')
        CONFIG=$SQUEEZE_DIR/configs/$(echo $entry | awk '{print $2}')
        LOG_NAME="${NAME}_e20_rc_$(date +%Y%m%d_%H%M%S)"

        echo "Launching $NAME on GPU $GPU -> logs/$LOG_NAME.log"

        CUDA_VISIBLE_DEVICES=$GPU python $SQUEEZE_DIR/train.py \
            --config $CONFIG \
            --snapshot-epochs 10 20 \
            > $SCRIPT_DIR/logs/$LOG_NAME.log 2>&1 &

        PIDS+=($!)
    done

    echo "Waiting for batch (PIDs: ${PIDS[*]})..."
    for PID in "${PIDS[@]}"; do
        wait $PID && echo "PID $PID done" || echo "PID $PID FAILED"
    done
    echo "Batch done, continuing..."
done

echo "All models finished."

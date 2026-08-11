#!/bin/bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SQUEEZE_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"

mkdir -p $SCRIPT_DIR/logs

# ---------------------------------------------------------------------------
# GPUs to use — one model per GPU, models run in parallel batches
# ---------------------------------------------------------------------------
GPUS=(0 1 2 3)
N_GPUS=${#GPUS[@]}

MODELS=(
    "resnet18     imagenet_nette_resnet18_e300_new-param_randomcrop.yml"
    "mobilenetv2  imagenet_nette_mobilenetv2_e300_new-param_randomcrop.yml"
    "shufflenetv2 imagenet_nette_shufflenetv2_e300_new-param_randomcrop.yml"
    "densenet121  imagenet_nette_densenet121_e300_new-param_randomcrop.yml"
)

for i in "${!MODELS[@]}"; do
    entry="${MODELS[$i]}"
    GPU=${GPUS[$((i % N_GPUS))]}
    NAME=$(echo $entry | awk '{print $1}')
    CONFIG=$SQUEEZE_DIR/configs/$(echo $entry | awk '{print $2}')
    LOG_NAME="${NAME}_e300_new-param_rc_$(date +%Y%m%d_%H%M%S)"

    echo "========================================================"
    echo "  Starting training: $NAME e300 new-param  [GPU $GPU]"
    echo "  Config: $CONFIG"
    echo "  Log: $SCRIPT_DIR/logs/$LOG_NAME.log"
    echo "========================================================"

    CUDA_VISIBLE_DEVICES=$GPU python $SQUEEZE_DIR/train.py \
        --config $CONFIG \
        --snapshot-epochs 200 250 270 300 \
        > $SCRIPT_DIR/logs/$LOG_NAME.log 2>&1 &

    # wait after every N_GPUS jobs to avoid GPU oversubscription
    if (( (i + 1) % N_GPUS == 0 )); then
        wait
        echo "--- Batch $((( i + 1) / N_GPUS)) done ---"
    fi
done

wait
echo "All models finished."

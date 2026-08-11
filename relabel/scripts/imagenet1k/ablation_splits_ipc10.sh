#!/bin/bash
# Ablation: relabel_splits.py with various (batch-size, num-splits) settings -> validate
# ImageNet1k, IPC=10, fadrm+ syn data
#
# Settings:
#   GPU 0 -> bs=16,  splits=2  (baseline)
#   GPU 1 -> bs=16,  splits=4
#   GPU 2 -> bs=32,  splits=4
#   GPU 3 -> bs=64,  splits=8
#   GPU 4 -> bs=128, splits=16
#   GPU 5 -> bs=256, splits=32
#
# Usage: bash ablation_splits_ipc10.sh

IPC=10
MODEL=ResNet18
DATASET=imagenet1k
SYN_MODE=fadrm+

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELABEL_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"
FADRM_DIR="$(dirname "$RELABEL_DIR")"

source $SCRIPT_DIR/constants.sh

SYN_DATA=${Generated_Path}/generated_data/syn_data/${DATASET}/fadrm+_minscale0.08_ipc10
FKD_BASE=${Generated_Path}/generated_data/new_labels/${DATASET}
VAL_OUTPUT=${Generated_Path}/generated_data/validate_output

mkdir -p $SCRIPT_DIR/logs
mkdir -p $VAL_OUTPUT

# ----------------------------------------------------------
# Pipeline function: run_pipeline <BS> <NUM_SPLITS> <GPU_ID>
# ----------------------------------------------------------
run_pipeline() {
    local BS=$1
    local NUM_SPLITS=$2
    local GPU=$3

    local EXP_NAME="ablation_splits_bs${BS}_sp${NUM_SPLITS}_ipc${IPC}"
    local FKD_PATH=${FKD_BASE}/${EXP_NAME}
    local FKD_ACTUAL=${FKD_PATH}_bs${BS}_ipc${IPC}
    local RUN_NAME="${EXP_NAME}_run1"

    echo "[GPU${GPU}] ======== bs=${BS}  num-splits=${NUM_SPLITS}  exp=${EXP_NAME} ========"

    # Step 1: Relabel
    local FKD_EPOCH_COUNT=$(ls -d "${FKD_ACTUAL}/epoch_"* 2>/dev/null | wc -l)
    if [ "$FKD_EPOCH_COUNT" -ge 300 ]; then
        echo "[GPU${GPU}][Skip] Relabel already complete ($FKD_EPOCH_COUNT epochs)"
    else
        echo "[GPU${GPU}][Step 1] Relabel (${EXP_NAME})"
        CUDA_VISIBLE_DEVICES=$GPU python $RELABEL_DIR/relabel_splits.py \
            --syn-data-path $SYN_DATA \
            --fkd-path $FKD_PATH \
            --online \
            --teacher-model-name ResNet18 \
            -b $BS \
            --num-splits $NUM_SPLITS \
            -j 10 \
            --dataset-name $DATASET \
            --eval-mode F \
            --epochs 300 \
            --fkd-seed 42 \
            --min-scale-crops 0.08 \
            --max-scale-crops 1 \
            --use-fp16 \
            --mode 'fkd_save' \
            --mix-type 'cutmix' \
            2>&1 | tee $SCRIPT_DIR/logs/${EXP_NAME}_relabel.log || return 1
    fi

    # Step 2: Validate
    local VAL_DONE=$(find "$VAL_OUTPUT/$RUN_NAME" -name "*.pth.tar" 2>/dev/null | wc -l)
    if [ "$VAL_DONE" -ge 1 ]; then
        echo "[GPU${GPU}][Skip] Validate already complete ($RUN_NAME)"
    else
        echo "[GPU${GPU}][Step 2] Validate ($RUN_NAME)"
        CUDA_VISIBLE_DEVICES=$GPU python $FADRM_DIR/validate/train_fkd.py \
            --model $MODEL \
            --ipc $IPC \
            --exp-name $RUN_NAME \
            --original-data-path $SYN_DATA \
            --fkd-path $FKD_ACTUAL \
            --output-dir $VAL_OUTPUT \
            --batch-size $BS \
            --epochs 300 \
            --dataset-name $DATASET \
            --gradient-accumulation-steps 2 \
            --mix-type 'cutmix' \
            --cos \
            -j 10 \
            -T 20 \
            --val-dir $val_dir/$DATASET \
            --wandb \
            --wandb-project FADRM \
            2>&1 | tee $SCRIPT_DIR/logs/${RUN_NAME}_validate.log
        echo "[GPU${GPU}][Done] $RUN_NAME"
    fi
}

# ----------------------------------------------------------
# Launch all 6 pipelines in parallel, one per GPU
# ----------------------------------------------------------
run_pipeline 16  2  0 &
PID_0=$!

run_pipeline 16  4  1 &
PID_1=$!

run_pipeline 32  4  2 &
PID_2=$!

run_pipeline 64  8  3 &
PID_3=$!

run_pipeline 128 16 4 &
PID_4=$!

run_pipeline 256 32 5 &
PID_5=$!

wait $PID_0; STATUS_0=$?
wait $PID_1; STATUS_1=$?
wait $PID_2; STATUS_2=$?
wait $PID_3; STATUS_3=$?
wait $PID_4; STATUS_4=$?
wait $PID_5; STATUS_5=$?

echo "========================================================"
echo "[All done]"
echo "  bs=16  sp=2  -> exit=${STATUS_0}"
echo "  bs=16  sp=4  -> exit=${STATUS_1}"
echo "  bs=32  sp=4  -> exit=${STATUS_2}"
echo "  bs=64  sp=8  -> exit=${STATUS_3}"
echo "  bs=128 sp=16 -> exit=${STATUS_4}"
echo "  bs=256 sp=32 -> exit=${STATUS_5}"
echo "========================================================"

#!/bin/bash
# relabel_orig.py (no split, full-batch inference) bs=8 + validate
# ImageNet1k, IPC=10, fadrm+ syn data

export CUDA_VISIBLE_DEVICES=0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RELABEL_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"
FADRM_DIR="$(dirname "$RELABEL_DIR")"

source $FADRM_DIR/config.sh

BS=16
IPC=10
MODEL=ResNet18
DATASET=imagenet1k

SYN_DATA=/data/hulk/jiacheng/Information_vanishing_solution/generated_data/syn_data/imagenet1k/fadrm+_minscale0.08_ipc10
FKD_BASE=${Main_Data_Path}/generated_data/new_labels/${DATASET}
VAL_OUTPUT=${Main_Data_Path}/generated_data/validate_output
VAL_DIR=${val_dir}/${DATASET}

EXP_NAME="ablation_split2_bs${BS}_ipc${IPC}"
FKD_PATH=${FKD_BASE}/${EXP_NAME}
FKD_ACTUAL=/data/hulk/jiacheng/Information_vanishing_solution/generated_data/new_labels/imagenet1k/ablation_splits_bs16_sp2_ipc10_bs16_ipc10
RUN_NAME="${EXP_NAME}_run1"

mkdir -p $SCRIPT_DIR/logs
mkdir -p $VAL_OUTPUT

echo "======== relabel_orig bs=${BS} ipc=${IPC} ========"

# Step 2: Validate
VAL_DONE=$(find "$VAL_OUTPUT/$RUN_NAME" -name "*.pth.tar" 2>/dev/null | wc -l)
if [ "$VAL_DONE" -ge 1 ]; then
    echo "[Skip] Validate already complete ($RUN_NAME)"
else
    echo "[Step 2] Validate -> $RUN_NAME"
    python $FADRM_DIR/validate/train_fkd.py \
        --model $MODEL \
        --ipc $IPC \
        --exp-name $RUN_NAME \
        --original-data-path $SYN_DATA \
        --fkd-path $FKD_ACTUAL \
        --output-dir $VAL_OUTPUT \
        --batch-size $BS \
        --epochs 300 \
        --dataset-name $DATASET \
        --gradient-accumulation-steps 1 \
        --mix-type 'cutmix' \
        --cos \
        -j 10 \
        -T 20 \
        --val-dir $VAL_DIR \
        2>&1 | tee $SCRIPT_DIR/logs/${RUN_NAME}_validate.log
    echo "[Done] $RUN_NAME"
fi

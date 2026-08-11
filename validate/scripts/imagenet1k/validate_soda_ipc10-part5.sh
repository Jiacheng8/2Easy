#!/bin/bash
set -e
export CUDA_VISIBLE_DEVICES=2
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PARENT_DIR="$(dirname "$SCRIPT_DIR")"
PARENT_DIR="$(dirname "$PARENT_DIR")"

source $SCRIPT_DIR/constants.sh

mode=soda
ipc=10

ODP=${Generated_Data_Path}/syn_data/${Dataset_Name}/${mode}_ipc${ipc}
FKD=${Generated_Data_Path}/new_labels/${Dataset_Name}/${mode}_bs${bs}_ipc${ipc}
OPD=${Generated_Data_Path}/validate_output

mkdir -p $SCRIPT_DIR/logs

for Model_Name in \
    WideResNet50_2; do

    EXP_NAME="${mode}_ipc${ipc}_${Model_Name}"
    echo "========================================================"
    echo "  Validating model=$Model_Name  exp=$EXP_NAME"
    echo "========================================================"

    python $PARENT_DIR/train_fkd.py \
        --model $Model_Name \
        --simple \
        --ipc $ipc \
        --exp-name $EXP_NAME \
        --original-data-path $ODP \
        --fkd-path $FKD \
        --output-dir $OPD \
        --batch-size $bs \
        --epochs 300 \
        --dataset-name $Dataset_Name \
        --gradient-accumulation-steps 2 \
        --mix-type cutmix \
        --cos \
        -j 10 \
        -T 20 \
        --val-dir $val_dir \
        --wandb \
        --wandb-project $Dataset_Name \
        --wandb-entity FADRM \
        2>&1 | tee $SCRIPT_DIR/logs/${EXP_NAME}.log

    echo "  [Done] model=$Model_Name"
done

echo "[Done] all models for ${mode}_ipc${ipc}"

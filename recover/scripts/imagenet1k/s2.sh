#!/bin/bash
export CUDA_VISIBLE_DEVICES=0
EXP_NAME="orig_s2"
IPC=10
bs=100

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPTS_DIR="$(dirname "$SCRIPT_DIR")"
RECOVER_DIR="$(dirname "$SCRIPTS_DIR")"
FADRM_DIR="$(dirname "$RECOVER_DIR")"
RELABEL_DIR="$FADRM_DIR/relabel"
VALIDATE_DIR="$FADRM_DIR/validate"

source $FADRM_DIR/config.sh

TEACHER_MODEL=/data/hulk/jiacheng/Information_vanishing_solution/pretrained_models/imagenet1k/resnet18_e90_rc/snapshots/ResNet18_ep0090.pth

Dataset_Name=imagenet1k
syn_data_dir=$Main_Data_Path/generated_data/syn_data/$Dataset_Name
fkd_dir=$Main_Data_Path/generated_data/new_labels/$Dataset_Name
patch_dir_full=$patch_dir/$Dataset_Name

mkdir -p $SCRIPT_DIR/logs

echo "=== Step 1: Recover ==="
python -u $RECOVER_DIR/recover_global.py \
    --exp-name $EXP_NAME \
    --apply-data-augmentation \
    --alpha 0.5 \
    --dataset-name $Dataset_Name \
    --input-size-lis 224 224 224 224 \
    --optimization-budgets 500 500 500 500 \
    --batch-size $bs \
    --syn-data-path $syn_data_dir \
    --patch-dir $patch_dir_full \
    --scale-min 0.08 \
    --pretrained-model-type offline \
    --teacher-model-list $TEACHER_MODEL \
    --lr 0.25 \
    --r-bn 0.01 \
    --ratio-threshold 0.4 \
    --store-best-images \
    --ipc-start 0 \
    --ipc-end $IPC \
    --initialisation-method "Patches" \
    --patch-diff "medium" > $SCRIPT_DIR/logs/${EXP_NAME}_recover.log 2>$SCRIPT_DIR/logs/${EXP_NAME}_recover.error

echo "=== Step 2: Relabel ==="
python $RELABEL_DIR/relabel.py \
    --syn-data-path $syn_data_dir/$EXP_NAME \
    --fkd-path $fkd_dir/$EXP_NAME \
    --multi-model \
    --model-choice $TEACHER_MODEL \
    -b $bs \
    -j 10 \
    --dataset-name $Dataset_Name \
    --eval-mode F \
    --epochs 300 \
    --fkd-seed 42 \
    --min-scale-crops 0.08 \
    --max-scale-crops 1 \
    --use-fp16 \
    --mode 'fkd_save' \
    --mix-type 'cutmix' > $SCRIPT_DIR/logs/${EXP_NAME}_relabel.log 2>$SCRIPT_DIR/logs/${EXP_NAME}_relabel.error

echo "=== Step 3: Validate ==="
python $VALIDATE_DIR/train_fkd.py \
    --model ResNet18 \
    --ipc $IPC \
    --exp-name $EXP_NAME \
    --original-data-path $syn_data_dir/$EXP_NAME \
    --fkd-path ${fkd_dir}/${EXP_NAME}_bs${bs}_ipc${IPC} \
    --output-dir $Main_Data_Path/generated_data/validate_output \
    --batch-size $bs \
    --epochs 300 \
    --dataset-name $Dataset_Name \
    --gradient-accumulation-steps 1 \
    --mix-type 'cutmix' \
    --wandb \
    --wandb-project $Dataset_Name \
    --cos \
    -j 10 \
    -T 20 \
    --val-dir $val_dir/$Dataset_Name > $SCRIPT_DIR/logs/${EXP_NAME}_validate.log 2>$SCRIPT_DIR/logs/${EXP_NAME}_validate.error

echo "Done."

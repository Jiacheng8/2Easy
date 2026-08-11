#!/bin/bash
# DELT recovery for cifar100, all IPC values (1, 10, 50)
#
# Usage: CUDA_VISIBLE_DEVICES=0 bash delt_all_ipc.sh

set -e
export CUDA_VISIBLE_DEVICES=4
# ---------------------------------------------------------------------------
# Directory resolution
# ---------------------------------------------------------------------------
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECOVER_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"
FADRM_DIR="$(dirname "$RECOVER_DIR")"
RELABEL_DIR="$FADRM_DIR/relabel"
VALIDATE_DIR="$FADRM_DIR/validate"

source "$SCRIPT_DIR/constants.sh"
val_dir=/data/hulk/jiacheng/Common/test_data/imagenet-nette

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATASET=imagenet-nette
EXP_NAME="DELT"

GLOBAL_CKPT=(
    "$Main_Data_Path/pretrained_models/imagenet-nette/resnet18_e50_rc/snapshots/ResNet18_ep0050.pth"
)

SYN_BASE=$Main_Data_Path/generated_data/syn_data/$DATASET
VAL_OUTPUT=$Main_Data_Path/generated_data/validate_output
mkdir -p "$SCRIPT_DIR/logs" "$VAL_OUTPUT"

echo "========================================================"
echo "  DELT recovery  dataset=$DATASET"
echo "========================================================"

# ---------------------------------------------------------------------------
# Step 2: Relabel — loop over all IPC values
# ---------------------------------------------------------------------------
for IPC in 1 10 50; do
    case $IPC in
        1)  BS=10  ;;
        10) BS=50  ;;
        50) BS=100 ;;
    esac

    SYN_DATA=$SYN_BASE/${EXP_NAME}_ipc${IPC}
    FKD_PATH=$Main_Data_Path/generated_data/new_labels/$DATASET/${EXP_NAME}

    echo "========================================================"
    echo "  Step 2: Relabeling  exp=$EXP_NAME  ipc=$IPC  bs=$BS"
    echo "========================================================"
    python -u "$RELABEL_DIR/relabel.py" \
        --syn-data-path      "$SYN_DATA" \
        --multi-model \
        --model-choice       "${GLOBAL_CKPT[@]}" \
        --fkd-path           "$FKD_PATH" \
        --dataset-name       $DATASET \
        --epochs             300 \
        --min-scale-crops    0.08 \
        --max-scale-crops    1 \
        --use-fp16 \
        --eval-mode          F \
        --mode               fkd_save \
        --fkd-seed           42 \
        --mix-type           cutmix \
        -b                   $BS \
        -j                   10 \
        2>&1 | tee "$SCRIPT_DIR/logs/${EXP_NAME}_ipc${IPC}_relabel.log"
done

# ---------------------------------------------------------------------------
# Step 3: Validate — for each IPC x model
# ---------------------------------------------------------------------------
for IPC in 1 10 50; do
    case $IPC in
        1)  BS=10  ;;
        10) BS=50  ;;
        50) BS=100 ;;
    esac

    SYN_DATA=$SYN_BASE/${EXP_NAME}_ipc${IPC}
    FKD_PATH=$Main_Data_Path/generated_data/new_labels/$DATASET/${EXP_NAME}
    FKD_ACTUAL=${FKD_PATH}_bs${BS}_ipc${IPC}

    for MODEL in ResNet50; do
        echo "========================================================"
        echo "  Step 3: Validate  exp=$EXP_NAME  ipc=$IPC  model=$MODEL"
        echo "========================================================"
        python -u "$VALIDATE_DIR/train_fkd.py" \
            --model              $MODEL \
            --ipc                $IPC \
            --exp-name           "${EXP_NAME}_ipc${IPC}_${MODEL}" \
            --original-data-path "$SYN_DATA" \
            --fkd-path           "$FKD_ACTUAL" \
            --output-dir         "$VAL_OUTPUT" \
            --batch-size         $BS \
            --epochs             300 \
            --dataset-name       $DATASET \
            --gradient-accumulation-steps 1 \
            --mix-type           cutmix \
            --cos \
            -j                   4 \
            -T                   20 \
            --val-dir            $val_dir \
            --wandb \
            --wandb-project      imagenet-nette \
            --wandb-entity       FADRM \
            2>&1 | tee "$SCRIPT_DIR/logs/${EXP_NAME}_ipc${IPC}_${MODEL}_validate.log"

        echo "[Done] $EXP_NAME  ipc=$IPC  model=$MODEL"
    done
done

echo "========================================================"
echo "  All done."
echo "========================================================"

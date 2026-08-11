#!/bin/bash
# s2-prune.sh for imagenet1k
# BN Taylor pruning + recover_ratio pipeline
#
# Key settings:
#   n-keep        12
#   alpha         0.3
#   r-bn-global   0.001

set -e
export CUDA_VISIBLE_DEVICES=0

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECOVER_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"
FADRM_DIR="$(dirname "$RECOVER_DIR")"
RELABEL_DIR="$FADRM_DIR/relabel"
VALIDATE_DIR="$FADRM_DIR/validate"

source "$SCRIPT_DIR/constants.sh"

# ---------------------------------------------------------------------------
IPC=10
MODEL=ResNet18
DATASET=imagenet1k

GLOBAL_CKPT=/data/hulk/jiacheng/Information_vanishing_solution/pretrained_models/imagenet1k/resnet18_e90_rc/snapshots/ResNet18_ep0090.pth

EXP_NAME="global-prune_ipc${IPC}"
Recover_NAME="$EXP_NAME"

SYN_BASE=$Main_Data_Path/generated_data/syn_data/$DATASET
SYN_DATA=$SYN_BASE/$Recover_NAME
FKD_PATH=$Main_Data_Path/generated_data/new_labels/$DATASET/$EXP_NAME
FKD_ACTUAL=${FKD_PATH}_bs${bs}_ipc${IPC}
VAL_OUTPUT=$Main_Data_Path/generated_data/validate_output
BN_CONFIG_PATH="$SCRIPT_DIR/logs/${EXP_NAME}_bn_config.json"

mkdir -p "$SCRIPT_DIR/logs"
echo "========================================================"
echo "  s2-prune imagenet1k: n-keep=12  alpha=0.5  r-bn-global=0.01  exp=$EXP_NAME"
echo "========================================================"


python $RECOVER_DIR/analyze_bn_grad_similarity.py \
  --model ResNet18 \
  --data-dir $patch_dir/$DATASET \
  --num-samples 100 \
  --similarity-threshold 0.6 \
  --output-dir recover/bn_grad_runs/resnet18
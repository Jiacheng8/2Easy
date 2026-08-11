#!/bin/bash
# structural-clusters_ensemble.sh
# Generate structural BN layer clusters for the 4 cifar100 teachers:
#   ResNet18, DenseNet121, MobileNetV2, ShuffleNetV2
#
# Uses generate_structural_clusters.py (block-structure grouping, no data needed).
# Outputs one summary .txt per model, compatible with --bn-cluster-config.

set -e
export CUDA_VISIBLE_DEVICES=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECOVER_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"

source "$SCRIPT_DIR/constants.sh"

DATASET=cifar100

CKPT_RESNET18=$Main_Data_Path/pretrained_models/cifar100/resnet18_e50_rc/snapshots/ResNet18_ep0050.pth
CKPT_DENSENET121=$Main_Data_Path/pretrained_models/cifar100/densenet121_e50_rc/snapshots/DenseNet121_ep0050.pth
CKPT_MOBILENETV2=$Main_Data_Path/pretrained_models/cifar100/mobilenetv2_e50_rc/snapshots/MobileNetV2_ep0050.pth
CKPT_SHUFFLENETV2=$Main_Data_Path/pretrained_models/cifar100/shufflenetv2_e50_rc/snapshots/ShuffleNetV2_ep0050.pth

MODELS=(
  "ResNet18"
  "DenseNet121"
  "MobileNetV2"
  "ShuffleNetV2"
)

CKPTS=(
  "$CKPT_RESNET18"
  "$CKPT_DENSENET121"
  "$CKPT_MOBILENETV2"
  "$CKPT_SHUFFLENETV2"
)

OUT_ROOT="$SCRIPT_DIR/logs/structural_clusters"

mkdir -p "$OUT_ROOT"
echo "========================================================"
echo "  cifar100 structural BN cluster generation (4 models)"
echo "  dataset=$DATASET"
echo "  out_root=$OUT_ROOT"
echo "========================================================"

for idx in "${!MODELS[@]}"; do
  MODEL="${MODELS[$idx]}"
  CKPT="${CKPTS[$idx]}"
  OUT_PATH="$OUT_ROOT/${MODEL}_structural_clusters.txt"

  echo "--------------------------------------------------------"
  echo "  Generating structural clusters for $MODEL"
  echo "  ckpt=$CKPT"
  echo "  output=$OUT_PATH"
  echo "--------------------------------------------------------"

  python -u "$RECOVER_DIR/generate_structural_clusters.py" \
    --model "$MODEL" \
    --weights-path "$CKPT" \
    --dataset-name "$DATASET" \
    --output-path "$OUT_PATH" \
    2>&1 | tee "$OUT_ROOT/${MODEL}_structural_clusters.log"
done

echo "========================================================"
echo "  Generated cluster files:"
for idx in "${!MODELS[@]}"; do
  MODEL="${MODELS[$idx]}"
  OUT_PATH="$OUT_ROOT/${MODEL}_structural_clusters.txt"
  if [ -f "$OUT_PATH" ]; then
    N_CLUSTERS=$(grep -c "Greedy cluster" "$OUT_PATH" || true)
    echo "    $MODEL: $OUT_PATH  ($N_CLUSTERS clusters)"
  fi
done
echo "[Done] cifar100 structural BN cluster generation"

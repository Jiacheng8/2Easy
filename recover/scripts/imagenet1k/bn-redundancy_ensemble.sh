#!/bin/bash
# bn-redundancy_ensemble.sh
# BN redundancy analysis for the 4 imagenet1k teachers:
#   ResNet18, DenseNet121, MobileNetV2, ShuffleNetV2
#
# Outputs per model:
#   - cosine similarity matrix / heatmap / dendrogram / clustering summaries
#   - metadata JSON from analyze_bn_grad_similarity.py
#   - a combined CSV summary using Otsu greedy sequential clustering for quick cross-model comparison

set -e
export CUDA_VISIBLE_DEVICES=3

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECOVER_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"
FADRM_DIR="$(dirname "$RECOVER_DIR")"

source "$SCRIPT_DIR/constants.sh"
source "$FADRM_DIR/config.sh"

IPC=10
DATASET=imagenet1k
# Speed-oriented defaults for ImageNet-1K BN redundancy analysis.
# The analyzer computes one image-gradient pass per BN layer and projects
# gradients on CPU, so overly large sample counts can lead to low GPU usage.
NUM_SAMPLES=100
BATCH_SIZE=100
PROJECTION_DIM=${PROJECTION_DIM:-1024}

CKPT_RESNET18=$Main_Data_Path/pretrained_models/imagenet1k/resnet18_e90_rc/snapshots/ResNet18_ep0090.pth
CKPT_DENSENET121=$Main_Data_Path/pretrained_models/imagenet1k/densenet121_e90_rc/snapshots/DenseNet121_ep0090.pth
CKPT_MOBILENETV2=$Main_Data_Path/pretrained_models/imagenet1k/mobilenetv2_e90_rc/snapshots/MobileNetV2_ep0090.pth
CKPT_SHUFFLENETV2=$Main_Data_Path/pretrained_models/imagenet1k/shufflenetv2_e90_rc/snapshots/ShuffleNetV2_ep0090.pth

MODELS=(
  "ResNet18"
  "Densenet121"
  "MobileNetV2"
  "ShuffleNetV2"
)

CKPTS=(
  "$CKPT_RESNET18"
  "$CKPT_DENSENET121"
  "$CKPT_MOBILENETV2"
  "$CKPT_SHUFFLENETV2"
)

OUT_ROOT="$SCRIPT_DIR/logs/bn_redundancy_ipc${IPC}"
SUMMARY_CSV="$OUT_ROOT/summary.csv"

mkdir -p "$OUT_ROOT"
echo "========================================================"
echo "  imagenet1k BN redundancy analysis (4 models)"
echo "  num_samples=$NUM_SAMPLES  batch_size=$BATCH_SIZE  projection_dim=$PROJECTION_DIM"
echo "  clustering=otsu_greedy_sequential"
echo "  apply_data_augmentation=False"
echo "  out_root=$OUT_ROOT"
echo "========================================================"

if [ ! -f "$CKPT_DENSENET121" ]; then
    echo "Waiting for DenseNet121 checkpoint: $CKPT_DENSENET121"
    while [ ! -f "$CKPT_DENSENET121" ]; do
        sleep 300
    done
    echo "Detected DenseNet121 checkpoint: $CKPT_DENSENET121"
fi

for idx in "${!MODELS[@]}"; do
  MODEL="${MODELS[$idx]}"
  CKPT="${CKPTS[$idx]}"
  OUT_DIR="$OUT_ROOT/$MODEL"

  echo "--------------------------------------------------------"
  echo "  Running BN redundancy analysis for $MODEL"
  echo "  ckpt=$CKPT"
  echo "--------------------------------------------------------"

  python -u "$RECOVER_DIR/analyze_bn_grad_similarity.py" \
    --model "$MODEL" \
    --weights-path "$CKPT" \
    --dataset-name "$DATASET" \
    --data-dir "$patch_dir/$DATASET" \
    --num-samples "$NUM_SAMPLES" \
    --no-normalize-by-r-feature \
    --batch-size "$BATCH_SIZE" \
    --projection-dim "$PROJECTION_DIM" \
    --device cuda \
    --input-size 224 \
    --output-dir "$OUT_DIR" \
    2>&1 | tee "$OUT_ROOT/${MODEL}_bn_redundancy.log"
done

python - "$OUT_ROOT" "$SUMMARY_CSV" <<'PY'
import csv
import json
import os
import sys
import numpy as np

out_root = sys.argv[1]
summary_csv = sys.argv[2]
rows = []

for model in sorted(d for d in os.listdir(out_root) if os.path.isdir(os.path.join(out_root, d))):
    model_dir = os.path.join(out_root, model)
    meta_path = os.path.join(model_dir, "bn_grad_similarity_metadata.json")
    sim_path = os.path.join(model_dir, "bn_grad_similarity_matrix.npy")
    if not (os.path.exists(meta_path) and os.path.exists(sim_path)):
        continue

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    sim = np.load(sim_path)
    n = sim.shape[0]
    if n <= 1:
        offdiag = np.array([], dtype=np.float64)
        per_layer_max = np.array([0.0], dtype=np.float64)
        per_layer_mean = np.array([0.0], dtype=np.float64)
    else:
        mask = ~np.eye(n, dtype=bool)
        offdiag = sim[mask]
        per_layer_max = np.array([
            np.max(np.delete(sim[i], i)) for i in range(n)
        ], dtype=np.float64)
        per_layer_mean = np.array([
            np.mean(np.delete(sim[i], i)) for i in range(n)
        ], dtype=np.float64)

    natural_k = meta.get("natural_hierarchical_k", 1)
    greedy_summary = meta.get("greedy_sequential_cluster_summary", [])
    greedy_k = len(greedy_summary) if greedy_summary else 1
    greedy_threshold = float(meta.get("greedy_sequential_threshold", 1.0))
    rows.append({
        "model": model,
        "n_bn_layers": n,
        "greedy_sequential_k": greedy_k,
        "greedy_cluster_ratio": float(greedy_k / max(n, 1)),
        "greedy_sequential_threshold": greedy_threshold,
        "natural_hierarchical_k": natural_k,
        "natural_cluster_ratio": float(natural_k / max(n, 1)),
        "mean_pairwise_cosine": float(offdiag.mean()) if offdiag.size > 0 else 0.0,
        "max_pairwise_cosine": float(offdiag.max()) if offdiag.size > 0 else 0.0,
        "mean_layer_max_redundancy": float(per_layer_max.mean()),
        "mean_layer_mean_redundancy": float(per_layer_mean.mean()),
    })

rows.sort(key=lambda x: x["mean_layer_max_redundancy"], reverse=True)
with open(summary_csv, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else [
        "model", "n_bn_layers",
        "greedy_sequential_k", "greedy_cluster_ratio", "greedy_sequential_threshold",
        "natural_hierarchical_k", "natural_cluster_ratio",
        "mean_pairwise_cosine", "max_pairwise_cosine",
        "mean_layer_max_redundancy", "mean_layer_mean_redundancy",
    ])
    writer.writeheader()
    writer.writerows(rows)

print("Saved summary:", summary_csv)
for row in rows:
    print(
        f"{row['model']}: n_bn={row['n_bn_layers']}, "
        f"greedy_k={row['greedy_sequential_k']}, "
        f"greedy_threshold={row['greedy_sequential_threshold']:.6f}, "
        f"natural_k={row['natural_hierarchical_k']}, "
        f"mean_max_redundancy={row['mean_layer_max_redundancy']:.6f}, "
        f"mean_mean_redundancy={row['mean_layer_mean_redundancy']:.6f}"
    )
PY

echo "[Done] imagenet1k BN redundancy analysis"

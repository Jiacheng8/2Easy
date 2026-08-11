#!/bin/bash
# bn-redundancy_visualize.sh
# Regenerate all BN redundancy plots from precomputed .npy + metadata.json
# (no GPU / no gradient recomputation needed)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECOVER_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"

IPC=10
IN_ROOT="$SCRIPT_DIR/logs/bn_redundancy_ipc${IPC}"
MODELS=(ResNet18)

echo "========================================================"
echo "  cifar100 BN redundancy visualization"
echo "  input root: $IN_ROOT"
echo "========================================================"

for MODEL in "${MODELS[@]}"; do
    IN_DIR="$IN_ROOT/$MODEL"
    if [ ! -f "$IN_DIR/bn_grad_similarity_matrix.npy" ]; then
        echo "  [SKIP] $MODEL — no precomputed matrix found in $IN_DIR"
        continue
    fi
    echo "  Plotting $MODEL ..."
    python -u "$RECOVER_DIR/visualize_bn_grad_similarity.py" \
        --input-dir  "$IN_DIR" \
        --output-dir "$IN_DIR" \
        2>&1 | tee "$IN_ROOT/${MODEL}_visualize.log"
done

echo "[Done] all plots saved under $IN_ROOT"

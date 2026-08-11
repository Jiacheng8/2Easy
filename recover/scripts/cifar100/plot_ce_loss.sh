#!/bin/bash
# plot_ce_loss.sh
# Generates CE loss curve plots from ce_loss_log_ipc*.json produced by
# grad-cosine-log.sh.  Plots all teacher models on one figure per IPC.
#
# Usage:
#   bash plot_ce_loss.sh [IPC_START] [IPC_END] [SMOOTH_WINDOW]
#   Defaults: IPC_START=0  IPC_END=1  SMOOTH_WINDOW=10

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECOVER_DIR="$(dirname "$(dirname "$SCRIPT_DIR")")"

source "$SCRIPT_DIR/constants.sh"

# ---------------------------------------------------------------------------
# Configuration — must match grad-cosine-log.sh
# ---------------------------------------------------------------------------
IPC_START=${1:-0}
IPC_END=${2:-1}
SMOOTH_WINDOW=${3:-10}

DATASET=cifar100
EXP_NAME="grad-cosine_vis"
SYN_BASE=$Main_Data_Path/generated_data/syn_data/$DATASET
LOG_DIR="$SYN_BASE/$EXP_NAME"
FIG_DIR="$LOG_DIR/figures"

mkdir -p "$FIG_DIR"

# Derive bn-skip iteration boundaries from the same hyperparams used in
# grad-cosine-log.sh:
#   --optimization-budgets 500 500 500 500  → total 2000 iters
#   --bn-skip-ratio-start 0  --bn-skip-ratio-end 1
TOTAL_ITERS=2000
BN_SKIP_RATIO_START=0      # same as --bn-skip-ratio-start
BN_SKIP_RATIO_END=1        # same as --bn-skip-ratio-end
BN_SKIP_START=$(python3 -c "print(int($BN_SKIP_RATIO_START * $TOTAL_ITERS))")
BN_SKIP_END=$(python3 -c "print(int($BN_SKIP_RATIO_END   * $TOTAL_ITERS))")

echo "========================================================"
echo "  plot_ce_loss"
echo "  ipc-start=$IPC_START  ipc-end=$IPC_END"
echo "  smooth-window=$SMOOTH_WINDOW"
echo "  bn-skip=$BN_SKIP_START→$BN_SKIP_END  (of $TOTAL_ITERS total iters)"
echo "  log dir=$LOG_DIR"
echo "  fig dir=$FIG_DIR"
echo "========================================================"

for IPC_ID in $(seq "$IPC_START" $((IPC_END - 1))); do
    LOG_PATH="$LOG_DIR/ce_loss_log_ipc${IPC_ID}.json"
    OUT_PATH="$FIG_DIR/ce_loss_ipc${IPC_ID}.pdf"

    if [ ! -f "$LOG_PATH" ]; then
        echo "[skip] $LOG_PATH not found"
        continue
    fi

    echo "  plotting ipc=$IPC_ID  →  $OUT_PATH"
    python3 "$RECOVER_DIR/plot_ce_loss.py" \
        --log-path      "$LOG_PATH" \
        --bn-skip-start "$BN_SKIP_START" \
        --bn-skip-end   "$BN_SKIP_END" \
        --smooth-window "$SMOOTH_WINDOW" \
        --output        "$OUT_PATH"
done

echo "========================================================"
echo "  Done. Figures saved under $FIG_DIR/"
echo "========================================================"

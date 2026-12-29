#!/bin/bash
#SBATCH -J diffuchess-train
#SBATCH -A ASC26098
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 12:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

# Usage:
#   sbatch slurm/train.sbatch ar
#   sbatch slurm/train.sbatch mdm
#   sbatch slurm/train.sbatch proseco /path/to/mdm/latest.pt
#
# Tweak -p (e.g. gpu-a100, gpu-a100-small, gpu-a100-dev) and NGPUS for your queue.
set -euo pipefail

MODE="${1:-mdm}"
INIT_FROM="${2:-}"
NGPUS="${NGPUS:-3}"   # Lonestar6 gpu-a100 has 3 A100s/node; adjust if your node differs.

mkdir -p logs
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
VENV_PATH="${VENV_PATH:-$WORK/venvs/diffuchess}"
DATA_DIR="${DATA_DIR:-$SCRATCH/diffuchess/data/shards/v1}"
OUT_DIR="${OUT_DIR:-$SCRATCH/diffuchess/runs/${MODE}_$(date +%Y%m%d_%H%M%S)}"

source "$VENV_PATH/bin/activate"
cd "$REPO_DIR"

EXTRA_ARGS=()
if [[ -n "$INIT_FROM" ]]; then
  EXTRA_ARGS+=(--init-from "$INIT_FROM" --lr 1e-4 --max-steps 20000)
fi

if [[ "$NGPUS" -gt 1 ]]; then
  torchrun --standalone --nproc_per_node="$NGPUS" scripts/train.py \
    --data-dir "$DATA_DIR" \
    --out-dir "$OUT_DIR" \
    --mode "$MODE" \
    --d-model 512 \
    --n-layers 12 \
    --n-heads 8 \
    --ffn-dim 1408 \
    --batch-size 256 \
    --grad-accum 2 \
    --bf16 \
    --compile \
    --max-steps 50000 \
    "${EXTRA_ARGS[@]}"
else
  python scripts/train.py \
    --data-dir "$DATA_DIR" \
    --out-dir "$OUT_DIR" \
    --mode "$MODE" \
    --d-model 512 \
    --n-layers 12 \
    --n-heads 8 \
    --ffn-dim 1408 \
    --batch-size 256 \
    --grad-accum 2 \
    --bf16 \
    --compile \
    --max-steps 50000 \
    "${EXTRA_ARGS[@]}"
fi

#!/bin/bash
#SBATCH -J diffuchess-train-89m
#SBATCH -A ASC26098
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 08:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

# Scaling run: ~89.4M params (d=768, 12L, 12H, SwiGLU=2048) on Lonestar6 gpu-a100.
# 3x A100-PCIE-40GB, 256 GB RAM (--in-memory avoids BeeGFS random reads).
# Global batch = 3 * 256 * 2 = 1,536 (~418k tok/step).
# 16,300 steps ~= 25M positions (~6.8B tokens) ~= 1 epoch of a 25M shard.
# Est. runtime: ~3-4h for 20k mdm/ar steps, ~1.5-2h for 5k proseco steps (8h walltime = ~2x pad).
#
# Usage:
#   sbatch slurm/train_89m.sbatch mdm
#   sbatch slurm/train_89m.sbatch proseco $SCRATCH/diffuchess/runs/mdm_89m_<timestamp>_<jobid>/latest.pt
set -euo pipefail

MODE="${1:-mdm}"
INIT_FROM="${2:-}"
NGPUS="${NGPUS:-3}"

mkdir -p logs
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
VENV_PATH="${VENV_PATH:-$WORK/venvs/diffuchess}"
DATA_DIR="${DATA_DIR:-$SCRATCH/diffuchess/data/shards/v1}"
OUT_DIR="${OUT_DIR:-$SCRATCH/diffuchess/runs/${MODE}_89m_$(date +%Y%m%d_%H%M%S)_${SLURM_JOB_ID:-local}}"

source "$VENV_PATH/bin/activate"
cd "$REPO_DIR"

EXTRA_ARGS=()
if [[ -n "$INIT_FROM" ]]; then
  EXTRA_ARGS+=(--init-from "$INIT_FROM" --lr 8e-5 --min-lr 8e-6 --warmup-steps 500 --max-steps 5000)
fi

torchrun --standalone --nproc_per_node="$NGPUS" scripts/train.py \
  --data-dir "$DATA_DIR" \
  --out-dir "$OUT_DIR" \
  --mode "$MODE" \
  --d-model 768 \
  --n-layers 12 \
  --n-heads 12 \
  --ffn-dim 2048 \
  --batch-size 256 \
  --grad-accum 2 \
  --lr 2.5e-4 \
  --min-lr 2.5e-5 \
  --warmup-steps 1000 \
  --move-weight 6.0 \
  --a0-weight 12.0 \
  --in-memory \
  --bf16 \
  --compile \
  --save-every 2000 \
  --max-steps 20000 \
  "${EXTRA_ARGS[@]}"

#!/bin/bash
#SBATCH -J diffuchess-train-41m
#SBATCH -A ASC26098
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

# Lonestar6 gpu-a100: 3x NVIDIA A100-PCIE-40GB, 128 EPYC cores, 256 GB RAM.
# Effective global batch size = 3 GPUs * 256 * 2 = 1,536 (~418k tokens/step).
# Est. runtime: ~1-1.5h for 15k mdm/ar steps, ~35-45m for 5k proseco steps (4h walltime = ~2.5x pad).
#
# Usage:
#   sbatch slurm/train.sbatch ar
#   sbatch slurm/train.sbatch mdm
#   sbatch slurm/train.sbatch proseco $SCRATCH/diffuchess/runs/mdm_41m_<timestamp>_<jobid>/latest.pt
set -euo pipefail

MODE="${1:-mdm}"
INIT_FROM="${2:-}"
NGPUS="${NGPUS:-3}"

mkdir -p logs
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
VENV_PATH="${VENV_PATH:-$WORK/venvs/diffuchess}"
DATA_DIR="${DATA_DIR:-$SCRATCH/diffuchess/data/shards/v1}"
OUT_DIR="${OUT_DIR:-$SCRATCH/diffuchess/runs/${MODE}_41m_$(date +%Y%m%d_%H%M%S)_${SLURM_JOB_ID:-local}}"

source "$VENV_PATH/bin/activate"
cd "$REPO_DIR"

EXTRA_ARGS=()
if [[ -n "$INIT_FROM" ]]; then
  EXTRA_ARGS+=(--init-from "$INIT_FROM" --lr 1e-4 --min-lr 1e-5 --warmup-steps 500 --max-steps 5000)
fi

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
  --move-weight 6.0 \
  --a0-weight 12.0 \
  --in-memory \
  --bf16 \
  --compile \
  --max-steps 15000 \
  "${EXTRA_ARGS[@]}"

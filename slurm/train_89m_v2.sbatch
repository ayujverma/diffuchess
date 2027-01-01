#!/bin/bash
#SBATCH -J diffuchess-train-89m-v2
#SBATCH -A ASC26098
#SBATCH -p gpu-a100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 08:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

# v2 scaling run: same 89.4M backbone & 26.8M shard as v1, but fixes the two
# findings from v1's puzzle audit:
#   1. --mask-strategy causal_a0: whenever A_0 is masked, hide S_1..A_3 too so
#      the model cannot cheat by reading A_0 backwards from leaked S_1 squares.
#   2. --full-mask-prob 0.25 + --a0-weight 24.0: heavier pure P(A_0 | S_0) signal.
#   3. --wdl-t-min 0.99: train WDL head only on fully masked futures (clean vs AR).
#
# Est. runtime: ~5.5-6h for 20k mdm steps, ~2.5-3h for 5k proseco steps (8h pad).
#
# Usage:
#   sbatch slurm/train_89m_v2.sbatch mdm
#   sbatch slurm/train_89m_v2.sbatch proseco $SCRATCH/diffuchess/runs/mdm_89m_v2/latest.pt
set -euo pipefail

MODE="${1:-mdm}"
INIT_FROM="${2:-}"
NGPUS="${NGPUS:-3}"

mkdir -p logs
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
VENV_PATH="${VENV_PATH:-$WORK/venvs/diffuchess}"
DATA_DIR="${DATA_DIR:-$SCRATCH/diffuchess/data/shards/v1}"
OUT_DIR="${OUT_DIR:-$SCRATCH/diffuchess/runs/${MODE}_89m_v2_$(date +%Y%m%d_%H%M%S)_${SLURM_JOB_ID:-local}}"

set +u
module load python/3.12.11 2>/dev/null || true
set -u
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
  --mask-strategy causal_a0 \
  --full-mask-prob 0.25 \
  --wdl-t-min 0.99 \
  --move-weight 6.0 \
  --a0-weight 24.0 \
  --in-memory \
  --bf16 \
  --compile \
  --save-every 2000 \
  --max-steps 20000 \
  "${EXTRA_ARGS[@]}"

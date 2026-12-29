#!/bin/bash
#SBATCH -J diffuchess-eval
#SBATCH -A ASC26098
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

# Usage: sbatch slurm/eval_puzzles.sbatch /path/to/checkpoint.pt
set -euo pipefail

CKPT="${1:?pass checkpoint path as arg 1}"
mkdir -p logs results
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
VENV_PATH="${VENV_PATH:-$WORK/venvs/diffuchess}"
PUZZLES="${PUZZLES:-$SCRATCH/diffuchess/data/shards/v1/val_puzzles.jsonl}"

source "$VENV_PATH/bin/activate"
cd "$REPO_DIR"

for MODE in plain remdm r2d proseco verifier_soft verifier_hard; do
  echo "[eval] mode=$MODE"
  python scripts/eval_puzzles.py \
    --checkpoint "$CKPT" \
    --puzzles "$PUZZLES" \
    --mode "$MODE" \
    --steps 16 \
    --correction-rounds 2 \
    --limit 2000 \
    --out-json "results/puzzles_${MODE}.json"
done

# Test reading A_0 directly from the first denoising step.
python scripts/eval_puzzles.py \
  --checkpoint "$CKPT" \
  --puzzles "$PUZZLES" \
  --mode plain \
  --steps 16 \
  --step1-readout \
  --limit 2000 \
  --out-json "results/puzzles_step1_readout.json"

#!/bin/bash
#SBATCH -J diffuchess-eval
#SBATCH -A ASC26098
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

# Usage:
#   sbatch slurm/eval_puzzles.sbatch /path/to/checkpoint.pt
#   sbatch slurm/eval_puzzles.sbatch /path/to/checkpoint.pt ar
# Optional env vars: RUN_TAG, LIMIT (default 2000), STEPS (default 16), CORRECTION_ROUNDS (default 2), PUZZLES
set -euo pipefail

CKPT="${1:?pass checkpoint path as arg 1}"
EVAL_SET="${2:-auto}"
LIMIT="${LIMIT:-2000}"
STEPS="${STEPS:-16}"
CORRECTION_ROUNDS="${CORRECTION_ROUNDS:-2}"

REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
VENV_PATH="${VENV_PATH:-$WORK/venvs/diffuchess}"
PUZZLES="${PUZZLES:-$SCRATCH/diffuchess/data/shards/v1/val_puzzles.jsonl}"

# Derive a unique subdirectory from the checkpoint's run folder so parallel
# eval jobs for ar_89m, mdm_89m, and proseco_89m never overwrite each other.
DEFAULT_TAG="$(basename "$(dirname "$CKPT")")"
if [[ -z "$DEFAULT_TAG" || "$DEFAULT_TAG" == "." || "$DEFAULT_TAG" == "/" ]]; then
  DEFAULT_TAG="$(basename "$CKPT" .pt)_${SLURM_JOB_ID:-local}"
fi
RUN_TAG="${RUN_TAG:-$DEFAULT_TAG}"
OUT_DIR="${OUT_DIR:-$REPO_DIR/results/${RUN_TAG}}"

mkdir -p logs "$OUT_DIR"
source "$VENV_PATH/bin/activate"
cd "$REPO_DIR"

if [[ "$EVAL_SET" == "auto" ]]; then
  CKPT_MODE="$(python -c "import sys, torch; print(torch.load(sys.argv[1], map_location='cpu', weights_only=False).get('mode', 'mdm'))" "$CKPT")"
  if [[ "$CKPT_MODE" == "ar" ]]; then
    EVAL_SET="ar"
  else
    EVAL_SET="diffusion"
  fi
fi

cat > "$OUT_DIR/run_info.txt" <<EOF
run_tag=$RUN_TAG
checkpoint=$CKPT
eval_set=$EVAL_SET
limit=$LIMIT
steps=$STEPS
correction_rounds=$CORRECTION_ROUNDS
puzzles=$PUZZLES
slurm_job_id=${SLURM_JOB_ID:-local}
git_commit=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
timestamp=$(date -u +%Y-%m-%dT%H:%M:%SZ)
EOF

echo "[eval] run_tag=$RUN_TAG eval_set=$EVAL_SET out_dir=$OUT_DIR"

if [[ "$EVAL_SET" == "ar" ]]; then
  python scripts/eval_puzzles.py \
    --checkpoint "$CKPT" \
    --puzzles "$PUZZLES" \
    --mode ar \
    --limit "$LIMIT" \
    --out-json "$OUT_DIR/puzzles_ar.json"
else
  for MODE in plain remdm r2d proseco verifier_soft verifier_hard; do
    echo "[eval] mode=$MODE"
    python scripts/eval_puzzles.py \
      --checkpoint "$CKPT" \
      --puzzles "$PUZZLES" \
      --mode "$MODE" \
      --steps "$STEPS" \
      --correction-rounds "$CORRECTION_ROUNDS" \
      --limit "$LIMIT" \
      --out-json "$OUT_DIR/puzzles_${MODE}.json"
  done

  # Test reading A_0 directly from the first denoising step.
  python scripts/eval_puzzles.py \
    --checkpoint "$CKPT" \
    --puzzles "$PUZZLES" \
    --mode plain \
    --steps "$STEPS" \
    --step1-readout \
    --limit "$LIMIT" \
    --out-json "$OUT_DIR/puzzles_step1_readout.json"
fi

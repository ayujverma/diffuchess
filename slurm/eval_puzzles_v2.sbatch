#!/bin/bash
#SBATCH -J diffuchess-eval-v2
#SBATCH -A ASC26098
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 02:30:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

# Evaluate a v2 diffusion checkpoint across v1 + v2 decoding modes into an
# isolated results/<RUN_TAG>/ directory (zero overlap with v1 evals).
#
# Usage:
#   sbatch slurm/eval_puzzles_v2.sbatch $SCRATCH/diffuchess/runs/mdm_89m_v2/latest.pt
set -euo pipefail

CKPT="${1:?pass checkpoint path as arg 1}"
LIMIT="${LIMIT:-2000}"
STEPS="${STEPS:-16}"
CORRECTION_ROUNDS="${CORRECTION_ROUNDS:-2}"

REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
VENV_PATH="${VENV_PATH:-$WORK/venvs/diffuchess}"
PUZZLES="${PUZZLES:-$SCRATCH/diffuchess/data/shards/v1/val_puzzles.jsonl}"

DEFAULT_TAG="$(basename "$(dirname "$CKPT")")"
if [[ -z "$DEFAULT_TAG" || "$DEFAULT_TAG" == "." || "$DEFAULT_TAG" == "/" ]]; then
  DEFAULT_TAG="$(basename "$CKPT" .pt)_${SLURM_JOB_ID:-local}"
fi
RUN_TAG="${RUN_TAG:-$DEFAULT_TAG}"
OUT_DIR="${OUT_DIR:-$REPO_DIR/results/${RUN_TAG}}"

mkdir -p logs "$OUT_DIR"
set +u
module load python/3.12.11 2>/dev/null || true
set -u
source "$VENV_PATH/bin/activate"
cd "$REPO_DIR"

cat > "$OUT_DIR/run_info.txt" <<EOF
run_tag=$RUN_TAG
checkpoint=$CKPT
eval_set=diffusion_v2
limit=$LIMIT
steps=$STEPS
correction_rounds=$CORRECTION_ROUNDS
puzzles=$PUZZLES
slurm_job_id=${SLURM_JOB_ID:-local}
git_commit=$(git rev-parse --short HEAD 2>/dev/null || echo unknown)
timestamp=$(date -u +%Y-%m-%dT%H:%M:%SZ)
EOF

run_eval() {
  local name="$1"
  shift
  echo "[eval-v2] $name"
  python scripts/eval_puzzles.py \
    --checkpoint "$CKPT" \
    --puzzles "$PUZZLES" \
    --steps "$STEPS" \
    --correction-rounds "$CORRECTION_ROUNDS" \
    --limit "$LIMIT" \
    --out-json "$OUT_DIR/puzzles_${name}.json" \
    "$@"
}

run_eval plain                 --mode plain
run_eval move_first            --mode plain --move-first
run_eval step1_readout         --mode plain --step1-readout
run_eval remdm_logits          --mode remdm --remask-by logits
run_eval remdm_reveal_conf     --mode remdm --remask-by reveal_conf
run_eval r2d                   --mode r2d
run_eval proseco               --mode proseco
run_eval verifier_soft         --mode verifier_soft --move-first
run_eval verifier_hard         --mode verifier_hard --move-first
run_eval consensus8_step1      --mode plain --step1-readout --n-samples 8 --temperature 0.7

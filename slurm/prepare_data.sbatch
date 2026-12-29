#!/bin/bash
#SBATCH -J diffuchess-prep
#SBATCH -A ASC26098
#SBATCH -p normal
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 16
#SBATCH -t 12:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

# Adjust VENV_PATH and DATA_ROOT for your TACC system if needed.
set -euo pipefail

mkdir -p logs
REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
VENV_PATH="${VENV_PATH:-$WORK/venvs/diffuchess}"
DATA_ROOT="${DATA_ROOT:-$SCRATCH/diffuchess/data}"
RAW_DIR="$DATA_ROOT/raw"
SHARD_DIR="$DATA_ROOT/shards/v1"

mkdir -p "$RAW_DIR" "$SHARD_DIR"
source "$VENV_PATH/bin/activate"
cd "$REPO_DIR"

if [[ ! -f "$RAW_DIR/lichess_db_puzzle.csv.zst" ]]; then
  echo "[prep] downloading lichess puzzle db..."
  curl -fSL -o "$RAW_DIR/lichess_db_puzzle.csv.zst.part" \
    https://database.lichess.org/lichess_db_puzzle.csv.zst
  mv "$RAW_DIR/lichess_db_puzzle.csv.zst.part" "$RAW_DIR/lichess_db_puzzle.csv.zst"
fi

if [[ ! -f "$RAW_DIR/lichess_db_eval.jsonl.zst" ]]; then
  echo "[prep] downloading lichess eval db..."
  curl -fSL -o "$RAW_DIR/lichess_db_eval.jsonl.zst.part" \
    https://database.lichess.org/lichess_db_eval.jsonl.zst
  mv "$RAW_DIR/lichess_db_eval.jsonl.zst.part" "$RAW_DIR/lichess_db_eval.jsonl.zst"
fi

python scripts/prepare_data.py \
  --eval-zst "$RAW_DIR/lichess_db_eval.jsonl.zst" \
  --puzzle-zst "$RAW_DIR/lichess_db_puzzle.csv.zst" \
  --out-dir "$SHARD_DIR" \
  --n-plies 4 \
  --min-depth 16 \
  --max-evals 25000000 \
  --max-puzzles 2500000 \
  --val-puzzles 25000 \
  --val-evals 25000

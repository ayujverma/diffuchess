#!/bin/bash
#SBATCH -J diffuchess-fastchess
#SBATCH -A ASC26098
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
#SBATCH -e logs/%x-%j.err

# Headless Elo match via fastchess on Lonestar6.
# Requires `fastchess` and `stockfish` binaries on PATH (or passed via env vars).
# Usage: sbatch slurm/eval_fastchess.sbatch /path/to/checkpoint.pt proseco
set -euo pipefail

CKPT="${1:?pass checkpoint path as arg 1}"
MODE="${2:-proseco}"
FASTCHESS="${FASTCHESS:-fastchess}"
STOCKFISH="${STOCKFISH:-stockfish}"
OPP_ELO="${OPP_ELO:-1700}"
ROUNDS="${ROUNDS:-100}"  # 2 games per round (alternating colors)

REPO_DIR="${SLURM_SUBMIT_DIR:-$PWD}"
VENV_PATH="${VENV_PATH:-$WORK/venvs/diffuchess}"

DEFAULT_TAG="$(basename "$(dirname "$CKPT")")"
if [[ -z "$DEFAULT_TAG" || "$DEFAULT_TAG" == "." || "$DEFAULT_TAG" == "/" ]]; then
  DEFAULT_TAG="$(basename "$CKPT" .pt)_${SLURM_JOB_ID:-local}"
fi
RUN_TAG="${RUN_TAG:-$DEFAULT_TAG}"
OUT_DIR="${OUT_DIR:-$REPO_DIR/results/${RUN_TAG}}"

mkdir -p logs "$OUT_DIR"
source "$VENV_PATH/bin/activate"
cd "$REPO_DIR"

WRAPPER="$PWD/logs/run_engine_${SLURM_JOB_ID:-local}.sh"
cat > "$WRAPPER" <<EOF
#!/bin/bash
exec "$VENV_PATH/bin/python" "$REPO_DIR/scripts/uci_engine.py" \
  --checkpoint "$CKPT" --mode "$MODE" --steps 16 --correction-rounds 2
EOF
chmod +x "$WRAPPER"

"$FASTCHESS" \
  -engine cmd="$WRAPPER" name="diffuchess-${RUN_TAG}-${MODE}" \
  -engine cmd="$STOCKFISH" name="sf-${OPP_ELO}" option.UCI_LimitStrength=true option.UCI_Elo="$OPP_ELO" \
  -each tc=10+0.1 \
  -rounds "$ROUNDS" \
  -concurrency 1 \
  -pgnout "$OUT_DIR/match_${MODE}_vs_sf${OPP_ELO}.pgn"

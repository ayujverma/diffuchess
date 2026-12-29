# diffuchess

Discrete diffusion experiments for chess on TACC A100s (allocation `ASC26098`).

The codebase uses one shared Transformer backbone (`diffuchess/model.py`) so we can run clean apples-to-apples comparisons between:

- **AR baseline (`--mode ar`)**: causal next-token prediction over future `(action, state)` trajectories.
- **Masked diffusion (`--mode mdm`)**: DiffuSearch-style absorbing `[MASK]` diffusion with linear time weighting over the future.
- **ProSeCo self-correction (`--mode proseco`)**: adds a detached second forward pass so the model learns to detect and overwrite its own sampled mistakes (both illegal moves early and legal blunders later).

At inference time, `diffuchess/sampler.py` supports plain unmasking, confidence remasking (`remdm`), random remask-denoise (`r2d`), ProSeCo `t=0` refinement (`proseco`), `python-chess` rule-based verifier remasking (`verifier_soft` / `verifier_hard`), step-1 readout (`--step1-readout`), and parallel consensus (`--n-samples`).

## Representation

Each trajectory covers `H = 4` plies (`272` tokens total), canonicalized at the root so `S_0` is always White-to-move:

```text
[ S_0 (67) | A_0 (1) | S_1 (67) | A_1 (1) | S_2 (67) | A_2 (1) | S_3 (67) | A_3 (1) ]
```

Each 67-token state stores 64 board squares, side to move, a 4-bit castling mask, and the en passant square. `slot_emb` is shared across plies while `ply_emb` separates time steps. `S_0` is always frozen/unmasked during training and inference.

## Quickstart

```bash
pip install -r requirements.txt
pytest -q
```

### 1. Build training shards from Lichess (no Stockfish CPU run needed)

Both `lichess_db_eval.jsonl.zst` (~394M Stockfish-evaluated positions with PVs) and `lichess_db_puzzle.csv.zst` (~6.2M rated puzzles) are streamed directly without decompressing to disk:

```bash
python scripts/prepare_data.py \
  --eval-zst data/raw/lichess_db_eval.jsonl.zst \
  --puzzle-zst data/raw/lichess_db_puzzle.csv.zst \
  --out-dir data/shards/v1 \
  --min-depth 16 --max-evals 10000000 --max-puzzles 1000000 --val-puzzles 25000
```

On TACC: `sbatch slurm/prepare_data.sbatch`.

### 2. Train

```bash
# Single GPU or smoke test
python scripts/train.py --data-dir data/shards/v1 --out-dir runs/mdm --mode mdm --bf16

# Fine-tune ProSeCo on top of an MDM checkpoint
python scripts/train.py --data-dir data/shards/v1 --out-dir runs/proseco \
  --mode proseco --init-from runs/mdm/latest.pt --lr 1e-4 --max-steps 20000 --bf16
```

On TACC: `sbatch slurm/train.sbatch ar`, `sbatch slurm/train.sbatch mdm`, or `sbatch slurm/train.sbatch proseco runs/mdm/latest.pt`.

### 3. Evaluate on puzzles & play via UCI

```bash
python scripts/eval_puzzles.py \
  --checkpoint runs/proseco/latest.pt \
  --puzzles data/shards/v1/val_puzzles.jsonl \
  --mode proseco --steps 16 --correction-rounds 2 --limit 2000

# Connect to Cute Chess, Nibbler, fastchess, or lichess-bot
python3 scripts/uci_engine.py --checkpoint runs/proseco/latest.pt --mode proseco
```

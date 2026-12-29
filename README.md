# diffuchess

Discrete diffusion experiments for chess on TACC A100s (allocation `ASC26098`).

The codebase uses one shared Transformer backbone (`diffuchess/model.py`) so we can run clean apples-to-apples comparisons between:

- **AR baseline (`--mode ar`)**: causal next-token prediction over future `(action, state)` trajectories.
- **Masked diffusion (`--mode mdm`)**: DiffuSearch-style absorbing `[MASK]` diffusion with linear time weighting over the future.
- **ProSeCo self-correction (`--mode proseco`)**: adds a detached second forward pass so the model learns to detect and overwrite its own sampled mistakes (both illegal moves early and legal blunders later).

At inference time, `diffuchess/sampler.py` supports greedy AR rollout (`ar`), plain unmasking (`plain`), confidence remasking (`remdm`), random remask-denoise (`r2d`), ProSeCo `t=0` refinement (`proseco`), `python-chess` rule-based verifier remasking (`verifier_soft` / `verifier_hard`), step-1 readout (`--step1-readout`), and parallel consensus (`--n-samples`).

## Model Sizes

With `VOCAB_SIZE = 2065` (`NUM_MOVES = 1968`) and `H = 4` plies (`272` tokens):

- **41.23M (`slurm/train.sbatch`, default)**: `d_model=512`, `n_layers=12`, `n_heads=8`, `ffn_dim=1408`
- **89.36M (`slurm/train_89m.sbatch`, scaling)**: `d_model=768`, `n_layers=12`, `n_heads=12`, `ffn_dim=2048`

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
  --n-plies 4 --min-depth 16 \
  --max-evals 25000000 --max-puzzles 2500000 \
  --val-puzzles 25000 --val-evals 25000
```

On TACC: `sbatch slurm/prepare_data.sbatch` (uses `logs/.gitkeep` so `logs/` exists at submit time).

### 2. Train

```bash
# Single GPU or smoke test (matches slurm/train.sbatch loss weighting & flags)
python scripts/train.py --data-dir data/shards/v1 --out-dir runs/mdm \
  --mode mdm --move-weight 6.0 --a0-weight 12.0 --in-memory --bf16 --compile --max-steps 15000

# Fine-tune ProSeCo on top of an MDM checkpoint
python scripts/train.py --data-dir data/shards/v1 --out-dir runs/proseco \
  --mode proseco --init-from runs/mdm/latest.pt --lr 1e-4 --min-lr 1e-5 \
  --warmup-steps 500 --move-weight 6.0 --a0-weight 12.0 --in-memory --bf16 --compile --max-steps 5000
```

On TACC (Lonestar6 `gpu-a100`, 3x A100-40GB):

```bash
# 41.23M models
sbatch slurm/train.sbatch ar
sbatch slurm/train.sbatch mdm
sbatch slurm/train.sbatch proseco /path/to/mdm_41m_<timestamp>/latest.pt

# 89.36M scaling run
sbatch slurm/train_89m.sbatch mdm
sbatch slurm/train_89m.sbatch proseco /path/to/mdm_89m_<timestamp>/latest.pt
```

### 3. Evaluate, Analyze, Visualize & Play via UCI

```bash
# Lichess puzzle eval
python scripts/eval_puzzles.py \
  --checkpoint runs/proseco/latest.pt \
  --puzzles data/shards/v1/val_puzzles.jsonl \
  --mode proseco --steps 16 --correction-rounds 2 --limit 2000

# On TACC: puzzle sweep across all diffusion modes + step-1 readout
sbatch slurm/eval_puzzles.sbatch /path/to/checkpoint.pt

# On TACC: headless Elo match against Stockfish via fastchess
sbatch slurm/eval_fastchess.sbatch /path/to/checkpoint.pt proseco

# Imagination fidelity & opponent-deviation analysis
python scripts/analyze_deviation.py \
  --checkpoint runs/proseco/latest.pt --opponent random --games 20 --mode proseco

# Headless denoising animation & Blunder Doctor figure (matplotlib + Pillow)
python scripts/visualize_denoising.py denoise \
  --checkpoint runs/proseco/latest.pt --fen "<FEN>" --mode proseco --steps 12 --out figs/denoise.gif
python scripts/visualize_denoising.py blunder-doctor \
  --checkpoint runs/proseco/latest.pt --fen "<FEN>" --pv "<m0 m1 m2 m3>" --blunder "<uci>" --out figs/blunder_doctor.png

# Generate training / puzzle / imagination-fidelity plots
python scripts/plot_results.py \
  --runs runs/ar/metrics.jsonl runs/mdm/metrics.jsonl runs/proseco/metrics.jsonl \
  --puzzles results/puzzles_*.json --out-dir figs

# Connect to Cute Chess, Nibbler, fastchess, or lichess-bot
python3 scripts/uci_engine.py --checkpoint runs/proseco/latest.pt --mode proseco
```

# Running on Lonestar6 & Collecting Results

Quick reference for submitting the full `diffuchess` pipeline on TACC Lonestar6 (`ASC26098`) with zero file collisions, and copying the lightweight result files back to your Mac with `scp`.

## Walltimes (padded, not full 48h)

| Script | Queue | Est. runtime | Slurm `-t` | Padding |
|---|---|---|---|---|
| `slurm/prepare_data.sbatch` | `normal` | ~3-6 hrs | `12:00:00` | ~2x |
| `slurm/train_89m.sbatch` (`ar` / `mdm`) | `gpu-a100` | ~3-4 hrs | `08:00:00` | ~2x |
| `slurm/train_89m.sbatch` (`proseco`, 5k) | `gpu-a100` | ~1.5-2 hrs | `08:00:00` | ~4x |
| `slurm/train.sbatch` (`ar` / `mdm`, 41M) | `gpu-a100` | ~1-1.5 hrs | `04:00:00` | ~2.5-4x |
| `slurm/eval_puzzles.sbatch` | `gpu-a100-small` | ~15-45 min | `02:00:00` | ~2.5-8x |
| `slurm/eval_fastchess.sbatch` | `gpu-a100-small` | ~1-2 hrs | `04:00:00` | ~2-4x |

`gpu-a100` allows up to 8 nodes per job and plenty of concurrent submissions, so `ar_89m` and `mdm_89m` run in parallel right after data prep finishes.

## Submit the full dependency chain (zero overlap)

Run from your repo root on Lonestar6 (`git pull` first so you have the latest fixes):

```bash
# 1. Data prep (CPU, starts immediately)
PREP=$(sbatch --parsable slurm/prepare_data.sbatch)

# 2. Train AR and MDM in parallel once prep succeeds (explicit unique OUT_DIRs)
AR=$(sbatch --parsable --dependency=afterok:$PREP \
  --export=ALL,OUT_DIR=$SCRATCH/diffuchess/runs/ar_89m \
  slurm/train_89m.sbatch ar)

MDM=$(sbatch --parsable --dependency=afterok:$PREP \
  --export=ALL,OUT_DIR=$SCRATCH/diffuchess/runs/mdm_89m \
  slurm/train_89m.sbatch mdm)

# 3. Fine-tune ProSeCo from MDM once MDM finishes
PROSECO=$(sbatch --parsable --dependency=afterok:$MDM \
  --export=ALL,OUT_DIR=$SCRATCH/diffuchess/runs/proseco_89m \
  slurm/train_89m.sbatch proseco $SCRATCH/diffuchess/runs/mdm_89m/latest.pt)

# 4. Evaluate each checkpoint automatically into results/<run_tag>/
#    (eval_puzzles.sbatch auto-detects ar vs diffusion from the checkpoint)
EV_AR=$(sbatch --parsable --dependency=afterok:$AR \
  --export=ALL,RUN_TAG=ar_89m \
  slurm/eval_puzzles.sbatch $SCRATCH/diffuchess/runs/ar_89m/latest.pt)

EV_MDM=$(sbatch --parsable --dependency=afterok:$MDM \
  --export=ALL,RUN_TAG=mdm_89m \
  slurm/eval_puzzles.sbatch $SCRATCH/diffuchess/runs/mdm_89m/latest.pt)

EV_PROSECO=$(sbatch --parsable --dependency=afterok:$PROSECO \
  --export=ALL,RUN_TAG=proseco_89m \
  slurm/eval_puzzles.sbatch $SCRATCH/diffuchess/runs/proseco_89m/latest.pt)

echo "PREP=$PREP AR=$AR MDM=$MDM PROSECO=$PROSECO EV_AR=$EV_AR EV_MDM=$EV_MDM EV_PROSECO=$EV_PROSECO"
```

Check status anytime with `squeue -u $USER`.

Optional fastchess Elo matches (also isolated inside `results/<run_tag>/`):

```bash
sbatch --dependency=afterok:$PROSECO --export=ALL,RUN_TAG=proseco_89m \
  slurm/eval_fastchess.sbatch $SCRATCH/diffuchess/runs/proseco_89m/latest.pt proseco
```

## Where every output lives on Lonestar6

Assume `REPO_DIR` is where you ran `sbatch` (e.g. `$WORK/diffuchess`).

| What | Path on Lonestar6 | Size | Upload for analysis? |
|---|---|---|---|
| Data shard metadata | `$SCRATCH/diffuchess/data/shards/v1/train/meta.json` | ~1 KB | Yes |
| Training metrics (AR) | `$SCRATCH/diffuchess/runs/ar_89m/metrics.jsonl` | <1 MB | Yes |
| Training metrics (MDM) | `$SCRATCH/diffuchess/runs/mdm_89m/metrics.jsonl` | <1 MB | Yes |
| Training metrics (ProSeCo) | `$SCRATCH/diffuchess/runs/proseco_89m/metrics.jsonl` | <1 MB | Yes |
| Puzzle eval JSONs (AR) | `$REPO_DIR/results/ar_89m/puzzles_ar.json` + `run_info.txt` | <100 KB | Yes |
| Puzzle eval JSONs (MDM) | `$REPO_DIR/results/mdm_89m/puzzles_*.json` + `run_info.txt` | <1 MB | Yes |
| Puzzle eval JSONs (ProSeCo) | `$REPO_DIR/results/proseco_89m/puzzles_*.json` + `run_info.txt` | <1 MB | Yes |
| Fastchess PGNs (optional) | `$REPO_DIR/results/<run_tag>/match_*.pgn` | <5 MB | Yes |
| Slurm stdout/stderr logs | `$REPO_DIR/logs/*.out`, `$REPO_DIR/logs/*.err` | <1 MB | Only if debugging |
| Model checkpoints | `$SCRATCH/diffuchess/runs/<run>/latest.pt` | ~1 GB each | No (keep on TACC, only pull if playing locally) |

## Copy results back to your Mac with `scp`

Run these **on your Mac** (replace `<tacc_user>`, `<REPO_DIR>`, and `<SCRATCH_DIR>` — print them once on Lonestar6 with `echo "USER=$USER REPO=$PWD SCRATCH=$SCRATCH"`):

```bash
mkdir -p ~/diffuchess_results/{ar_89m,mdm_89m,proseco_89m,evals}

# 1. All puzzle eval JSONs + optional PGNs (small!)
scp -r <tacc_user>@ls6.tacc.utexas.edu:<REPO_DIR>/results/ ~/diffuchess_results/evals/

# 2. Training curves + shard metadata (small!)
scp <tacc_user>@ls6.tacc.utexas.edu:<SCRATCH_DIR>/diffuchess/runs/ar_89m/metrics.jsonl ~/diffuchess_results/ar_89m/
scp <tacc_user>@ls6.tacc.utexas.edu:<SCRATCH_DIR>/diffuchess/runs/mdm_89m/metrics.jsonl ~/diffuchess_results/mdm_89m/
scp <tacc_user>@ls6.tacc.utexas.edu:<SCRATCH_DIR>/diffuchess/runs/proseco_89m/metrics.jsonl ~/diffuchess_results/proseco_89m/
scp <tacc_user>@ls6.tacc.utexas.edu:<SCRATCH_DIR>/diffuchess/data/shards/v1/train/meta.json ~/diffuchess_results/

# 3. Optional: if any job errored or you want to inspect tok/s
scp -r <tacc_user>@ls6.tacc.utexas.edu:<REPO_DIR>/logs/ ~/diffuchess_results/logs/
```

Once those are on your Mac, zip them (`zip -r diffuchess_results.zip ~/diffuchess_results`) or upload the individual JSON/JSONL files right here and we can plot the curves, compare every mode, and build the blog figures.

## Quick notes on zero overlap
- `train.sbatch` and `train_89m.sbatch` append `_${SLURM_JOB_ID}` to default `OUT_DIR`s, and the dependency snippet above gives each run its own explicit folder (`ar_89m`, `mdm_89m`, `proseco_89m`).
- `eval_puzzles.sbatch` and `eval_fastchess.sbatch` isolate outputs under `results/<RUN_TAG>/` (defaulting to the checkpoint's parent folder name), so concurrent jobs never touch each other's JSON or PGN files.
- `eval_puzzles.sbatch` writes `run_info.txt` next to the JSONs recording the checkpoint path, git commit, job ID, and eval settings.
- `slurm/eval_puzzles.sbatch` checks `ckpt["mode"]` automatically, so passing an `ar` checkpoint runs `--mode ar` instead of diffusion modes.

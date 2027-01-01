"""Evaluate a checkpoint + sampler on held-out Lichess puzzles.

Reports:
    - First-move accuracy (exact match to puzzle's first solution move)
    - Full-puzzle solve rate (re-queries model after each opponent reply)
    - Accuracy broken down by Glicko-2 puzzle rating bucket
    - Per-ply raw legality and state-transition consistency of imagined futures

Example:
    python scripts/eval_puzzles.py \
        --checkpoint runs/mdm_41m/latest.pt \
        --puzzles data/shards/v1/val_puzzles.jsonl \
        --mode proseco --steps 16 --correction-rounds 2 --limit 1000
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import chess
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diffuchess.encoding import canonicalize_board, trajectory_legality_stats
from diffuchess.model import ChessTransformer, ModelConfig, get_best_device, strip_compile_prefix
from diffuchess.sampler import sample_move

VALID_MODES = ("ar", "plain", "remdm", "r2d", "proseco", "verifier_soft", "verifier_hard")


def load_model(ckpt_path: Path, device: torch.device) -> tuple[ChessTransformer, dict]:
    data = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(data["config"])
    model = ChessTransformer(cfg).to(device)
    model.load_state_dict(strip_compile_prefix(data["model"]))
    model.eval()
    return model, data


def rating_bucket(rating: int) -> str:
    if rating < 1200:
        return "<1200"
    if rating < 1600:
        return "1200-1599"
    if rating < 2000:
        return "1600-1999"
    if rating < 2400:
        return "2000-2399"
    return "2400+"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate diffuchess checkpoint on Lichess puzzles.")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--puzzles", type=Path, required=True)
    p.add_argument("--mode", default="plain", choices=VALID_MODES)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--correction-rounds", type=int, default=2)
    p.add_argument("--remask-frac", type=float, default=0.25)
    p.add_argument("--remask-by", choices=("logits", "reveal_conf"), default="logits")
    p.add_argument("--move-first", action="store_true", help="Commit A_0 on step 0 before denoising future squares")
    p.add_argument("--n-samples", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--step1-readout", action="store_true")
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    p.add_argument("--out-json", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    device = get_best_device() if args.device == "auto" else torch.device(args.device)
    model, ckpt = load_model(args.checkpoint, device)
    n_plies = model.cfg.n_plies

    first_ok = 0
    full_ok = 0
    total = 0
    verifier_fixes = 0
    bucket_total: dict[str, int] = defaultdict(int)
    bucket_first: dict[str, int] = defaultdict(int)
    bucket_full: dict[str, int] = defaultdict(int)
    ply_move_legal = [0] * n_plies
    ply_state_exact = [0] * max(0, n_plies - 1)

    t0 = time.time()
    with args.puzzles.open("r", encoding="utf-8") as f:
        for line in f:
            if args.limit > 0 and total >= args.limit:
                break
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            sol_moves = rec.get("solution_moves") or []
            if not sol_moves:
                continue
            board = chess.Board(rec["fen"])
            rating = int(rec.get("rating", 0))
            bname = rating_bucket(rating)

            solved = True
            first_match = False
            for i in range(0, len(sol_moves), 2):
                expected = sol_moves[i]
                res = sample_move(
                    model,
                    board,
                    mode=args.mode,
                    steps=args.steps,
                    correction_rounds=args.correction_rounds,
                    remask_frac=args.remask_frac,
                    n_samples=args.n_samples,
                    temperature=args.temperature,
                    step1_readout=args.step1_readout,
                    remask_by=args.remask_by,
                    move_first=args.move_first,
                )
                if i == 0:
                    verifier_fixes += res.verifier_remasks
                    check_board = canonicalize_board(board)[0] if model.cfg.canonicalized else board
                    stats = trajectory_legality_stats(res.final_seq, check_board, n_plies=n_plies)
                    for k, ok in enumerate(stats["move_legal"]):
                        ply_move_legal[k] += int(ok)
                    for k, ok in enumerate(stats["state_exact"]):
                        ply_state_exact[k] += int(ok)
                    if res.move.uci() == expected:
                        first_match = True
                        first_ok += 1

                if res.move.uci() != expected:
                    solved = False
                    break
                board.push(res.move)
                if i + 1 < len(sol_moves):
                    board.push_uci(sol_moves[i + 1])

            total += 1
            bucket_total[bname] += 1
            if first_match:
                bucket_first[bname] += 1
            if solved:
                full_ok += 1
                bucket_full[bname] += 1

    elapsed = time.time() - t0
    if total == 0:
        raise SystemExit("no puzzles evaluated")

    report = {
        "checkpoint": str(args.checkpoint),
        "step": int(ckpt.get("step", -1)),
        "mode": args.mode,
        "steps": args.steps,
        "correction_rounds": args.correction_rounds,
        "remask_frac": args.remask_frac,
        "remask_by": args.remask_by,
        "move_first": args.move_first,
        "n_samples": args.n_samples,
        "temperature": args.temperature,
        "step1_readout": args.step1_readout,
        "seed": args.seed,
        "total_puzzles": total,
        "first_move_acc": first_ok / total,
        "full_puzzle_acc": full_ok / total,
        "by_rating": {
            b: {
                "n": bucket_total[b],
                "first_acc": bucket_first[b] / bucket_total[b],
                "full_acc": bucket_full[b] / bucket_total[b],
            }
            for b in ["<1200", "1200-1599", "1600-1999", "2000-2399", "2400+"]
            if bucket_total[b] > 0
        },
        "ply_move_legal_rate": [v / total for v in ply_move_legal],
        "ply_state_exact_rate": [v / total for v in ply_state_exact],
        "avg_verifier_remasks": verifier_fixes / (total * max(args.n_samples, 1)),
        "seconds": elapsed,
    }

    print(json.dumps(report, indent=2))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with args.out_json.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()

"""Evaluate a checkpoint + sampler on held-out Lichess puzzles.

Reports:
    - First-move accuracy (exact match to puzzle's first solution move)
    - Full-puzzle solve rate (re-queries model after each opponent reply)
    - Accuracy broken down by Glicko-2 puzzle rating bucket
    - Per-ply raw legality and state-transition consistency of imagined futures

Example:
    python scripts/eval_puzzles.py \
        --checkpoint runs/mdm_50m/latest.pt \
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
from diffuchess.model import ChessTransformer, ModelConfig, strip_compile_prefix
from diffuchess.sampler import sample_move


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
    p.add_argument("--mode", default="plain")
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--correction-rounds", type=int, default=2)
    p.add_argument("--remask-frac", type=float, default=0.25)
    p.add_argument("--n-samples", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--step1-readout", action="store_true")
    p.add_argument("--limit", type=int, default=1000)
    p.add_argument("--out-json", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model(args.checkpoint, device)
    n_plies = model.cfg.n_plies

    first_ok = 0
    full_ok = 0
    total = 0
    verifier_fixes = 0
    bucket_total: dict[str, int] = defaultdict(int)
    bucket_full: dict[str, int] = defaultdict(int)
    ply_move_legal = [0] * n_plies
    ply_state_exact = [0] * max(0, n_plies - 1)

    t0 = time.time()
    with args.puzzles.open("r", encoding="utf-8") as f:
        for line in f:
            if args.limit > 0 and total >= args.limit:
                break
            rec = json.loads(line)
            board = chess.Board(rec["fen"])
            sol_moves = rec["solution_moves"]
            rating = int(rec.get("rating", 0))
            bname = rating_bucket(rating)

            solved = True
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
                        first_ok += 1

                if res.move.uci() != expected:
                    solved = False
                    break
                board.push(res.move)
                if i + 1 < len(sol_moves):
                    board.push_uci(sol_moves[i + 1])

            total += 1
            bucket_total[bname] += 1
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
        "n_samples": args.n_samples,
        "step1_readout": args.step1_readout,
        "total_puzzles": total,
        "first_move_acc": first_ok / total,
        "full_puzzle_acc": full_ok / total,
        "by_rating": {
            b: {"n": bucket_total[b], "full_acc": bucket_full[b] / bucket_total[b]}
            for b in ["<1200", "1200-1599", "1600-1999", "2000-2399", "2400+"]
            if bucket_total[b] > 0
        },
        "ply_move_legal_rate": [v / total for v in ply_move_legal],
        "ply_state_exact_rate": [v / total for v in ply_state_exact],
        "avg_verifier_remasks": verifier_fixes / total,
        "seconds": elapsed,
    }

    print(json.dumps(report, indent=2))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with args.out_json.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()

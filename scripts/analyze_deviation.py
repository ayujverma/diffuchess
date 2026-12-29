"""Measure imagination fidelity and opponent-deviation effects during real games.

Directly answers the core blog question: how often does an opponent match the
move our diffusion model imagined at A_1, and how much worse does the model
play when the opponent deviates?

Uses Stockfish ONLY post-hoc (optional `--judge-engine`) to compute centipawn
loss of our model's NEXT move after expected vs. unexpected opponent replies.

Examples:
    # Quick check against a built-in random opponent (no external engine needed)
    python scripts/analyze_deviation.py \
        --checkpoint runs/mdm/latest.pt --opponent random --games 20 --mode proseco

    # Against Stockfish capped at depth 4 (plus post-hoc judge at depth 12)
    python scripts/analyze_deviation.py \
        --checkpoint runs/mdm/latest.pt \
        --opponent /path/to/stockfish --opp-depth 4 \
        --judge-engine /path/to/stockfish --judge-depth 12 \
        --games 50 --mode proseco --out-json results/deviation_sf4.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import chess
import chess.engine
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diffuchess.encoding import canonicalize_board, trajectory_legality_stats
from diffuchess.model import ChessTransformer, ModelConfig, get_best_device, strip_compile_prefix
from diffuchess.sampler import sample_move


def load_model(ckpt_path: Path, device: torch.device) -> ChessTransformer:
    data = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(data["config"])
    model = ChessTransformer(cfg).to(device)
    model.load_state_dict(strip_compile_prefix(data["model"]))
    model.eval()
    return model


def _eval_move_cpl(
    judge: chess.engine.SimpleEngine,
    board: chess.Board,
    played: chess.Move,
    depth: int,
) -> float:
    """Post-hoc centipawn loss of `played` relative to judge's best move."""
    limit = chess.engine.Limit(depth=depth)
    info_best = judge.analyse(board, limit)
    best_cp = info_best["score"].pov(board.turn).score(mate_score=1000) or 0
    board_after = board.copy(stack=True)
    board_after.push(played)
    info_after = judge.analyse(board_after, limit)
    # After pushing, score from opponent POV is negated to recover our POV.
    played_cp = -(info_after["score"].pov(board_after.turn).score(mate_score=1000) or 0)
    return float(max(0.0, best_cp - played_cp))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Analyze PV survival and opponent deviation.")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--opponent", required=True, help="'random' or path to a UCI engine binary")
    p.add_argument("--opp-depth", type=int, default=4)
    p.add_argument("--opp-elo", type=int, default=None, help="Optional UCI_Elo cap if opponent supports it")
    p.add_argument("--judge-engine", type=Path, default=None, help="Optional post-hoc engine for CPL scoring")
    p.add_argument("--judge-depth", type=int, default=12)
    p.add_argument("--mode", default="plain")
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--correction-rounds", type=int, default=2)
    p.add_argument("--n-samples", type=int, default=1)
    p.add_argument("--games", type=int, default=20)
    p.add_argument("--max-plies", type=int, default=80)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out-json", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = get_best_device()
    model = load_model(args.checkpoint, device)
    n_plies = model.cfg.n_plies

    opp_engine: chess.engine.SimpleEngine | None = None
    if args.opponent != "random":
        opp_engine = chess.engine.SimpleEngine.popen_uci(args.opponent)
        if args.opp_elo is not None:
            opp_engine.configure({"UCI_LimitStrength": True, "UCI_Elo": args.opp_elo})

    judge: chess.engine.SimpleEngine | None = None
    if args.judge_engine is not None:
        judge = chess.engine.SimpleEngine.popen_uci(str(args.judge_engine))

    wins = draws = losses = unfinished = 0
    opp_matched = 0
    opp_total = 0
    cpl_on_match: list[float] = []
    cpl_on_deviate: list[float] = []
    ply_move_legal = [0] * n_plies
    ply_state_exact = [0] * max(0, n_plies - 1)
    total_model_moves = 0

    t0 = time.time()
    try:
        for g in range(args.games):
            model_color = chess.WHITE if g % 2 == 0 else chess.BLACK
            board = chess.Board()
            prev_imagined_opp_reply: str | None = None
            prev_turn_was_matched: bool | None = None

            for _ in range(args.max_plies):
                if board.is_game_over():
                    break

                if board.turn == model_color:
                    res = sample_move(
                        model,
                        board,
                        mode=args.mode,
                        steps=args.steps,
                        correction_rounds=args.correction_rounds,
                        n_samples=args.n_samples,
                    )
                    total_model_moves += 1

                    check_board = canonicalize_board(board)[0] if model.cfg.canonicalized else board
                    stats = trajectory_legality_stats(res.final_seq, check_board, n_plies=n_plies)
                    for k, ok in enumerate(stats["move_legal"]):
                        ply_move_legal[k] += int(ok)
                    for k, ok in enumerate(stats["state_exact"]):
                        ply_state_exact[k] += int(ok)

                    if judge is not None and prev_turn_was_matched is not None:
                        cpl = _eval_move_cpl(judge, board, res.move, args.judge_depth)
                        if prev_turn_was_matched:
                            cpl_on_match.append(cpl)
                        else:
                            cpl_on_deviate.append(cpl)

                    # Store imagined opponent reply (ply 1 of our PV, if it matched our chosen move).
                    if len(res.pv_moves) >= 2 and res.pv_moves[0] == res.move.uci():
                        prev_imagined_opp_reply = res.pv_moves[1]
                    else:
                        prev_imagined_opp_reply = None

                    board.push(res.move)
                else:
                    if opp_engine is None:
                        legal = list(board.legal_moves)
                        opp_mv = legal[int(rng.integers(0, len(legal)))]
                    else:
                        opp_mv = opp_engine.play(board, chess.engine.Limit(depth=args.opp_depth)).move
                        if opp_mv is None:
                            break

                    if prev_imagined_opp_reply is not None:
                        matched = opp_mv.uci() == prev_imagined_opp_reply
                        opp_matched += int(matched)
                        opp_total += 1
                        prev_turn_was_matched = matched
                    else:
                        prev_turn_was_matched = None

                    board.push(opp_mv)

            result = board.result(claim_draw=True)
            if result == "1-0":
                wins += int(model_color == chess.WHITE)
                losses += int(model_color == chess.BLACK)
            elif result == "0-1":
                wins += int(model_color == chess.BLACK)
                losses += int(model_color == chess.WHITE)
            elif result == "1/2-1/2":
                draws += 1
            else:
                unfinished += 1
    finally:
        if opp_engine is not None:
            opp_engine.quit()
        if judge is not None:
            judge.quit()

    finished = wins + draws + losses
    report = {
        "checkpoint": str(args.checkpoint),
        "opponent": args.opponent,
        "mode": args.mode,
        "games": args.games,
        "finished_games": finished,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "unfinished": unfinished,
        "score_rate": (wins + 0.5 * draws) / finished if finished > 0 else None,
        "opp_reply_match_rate": opp_matched / max(1, opp_total),
        "opp_reply_observations": opp_total,
        "ply_move_legal_rate": [v / max(1, total_model_moves) for v in ply_move_legal],
        "ply_state_exact_rate": [v / max(1, total_model_moves) for v in ply_state_exact],
        "avg_cpl_after_match": float(np.mean(cpl_on_match)) if cpl_on_match else None,
        "n_cpl_match": len(cpl_on_match),
        "avg_cpl_after_deviate": float(np.mean(cpl_on_deviate)) if cpl_on_deviate else None,
        "n_cpl_deviate": len(cpl_on_deviate),
        "seconds": time.time() - t0,
    }
    print(json.dumps(report, indent=2))
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        with args.out_json.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()

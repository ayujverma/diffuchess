#!/usr/bin/env python3
"""Minimal UCI engine wrapper for Cute Chess, Nibbler, fastchess, and lichess-bot.

Speaks strict UCI on stdout (always flushed); diagnostics go to stderr only.
Sends the model's legal imagined PV and WDL-derived centipawn estimate via
`info` lines so you can watch its planned line right inside a desktop GUI.

Example:
    python3 scripts/uci_engine.py --checkpoint runs/proseco_41m/latest.pt \
        --mode proseco --steps 16 --correction-rounds 2
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import chess
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diffuchess.model import ChessTransformer, ModelConfig, get_best_device, strip_compile_prefix
from diffuchess.sampler import sample_move

VALID_MODES = ("ar", "plain", "remdm", "r2d", "proseco", "verifier_soft", "verifier_hard")


def wdl_to_cp(wdl_probs: list[float]) -> int:
    if len(wdl_probs) != 3:
        return 0
    win_score = max(1e-4, min(1.0 - 1e-4, wdl_probs[2] + 0.5 * wdl_probs[1]))
    cp = 400.0 * math.log10(win_score / (1.0 - win_score))
    return int(max(-1000, min(1000, round(cp))))


def load_model(ckpt_path: Path, device: torch.device) -> ChessTransformer:
    data = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(data["config"])
    model = ChessTransformer(cfg).to(device)
    model.load_state_dict(strip_compile_prefix(data["model"]))
    model.eval()
    return model


def parse_position(parts: list[str]) -> chess.Board:
    if len(parts) < 2:
        return chess.Board()
    if parts[1] == "startpos":
        board = chess.Board()
        moves_idx = 3 if len(parts) > 2 and parts[2] == "moves" else len(parts)
    elif parts[1] == "fen":
        if "moves" in parts:
            m_pos = parts.index("moves")
            fen = " ".join(parts[2:m_pos])
            moves_idx = m_pos + 1
        else:
            fen = " ".join(parts[2:])
            moves_idx = len(parts)
        board = chess.Board(fen)
    else:
        return chess.Board()

    for uci in parts[moves_idx:]:
        board.push_uci(uci)
    return board


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="UCI wrapper for diffuchess.")
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--mode", default="plain", choices=VALID_MODES)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--correction-rounds", type=int, default=2)
    p.add_argument("--remask-frac", type=float, default=0.25)
    p.add_argument("--n-samples", type=int, default=1)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--step1-readout", action="store_true")
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda", "mps"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = get_best_device() if args.device == "auto" else torch.device(args.device)

    model: ChessTransformer | None = None
    board = chess.Board()

    def ensure_loaded() -> ChessTransformer:
        nonlocal model
        if model is None:
            print(f"[uci] loading {args.checkpoint} on {device} ...", file=sys.stderr, flush=True)
            model = load_model(args.checkpoint, device)
        return model

    for raw in sys.stdin:
        parts = raw.strip().split()
        if not parts:
            continue
        cmd = parts[0]

        if cmd == "uci":
            print(f"id name diffuchess-{args.mode}")
            print("id author ayujverma")
            print(f"option name Steps type spin default {args.steps} min 1 max 128")
            print(f"option name CorrectionRounds type spin default {args.correction_rounds} min 0 max 32")
            print(f"option name Samples type spin default {args.n_samples} min 1 max 64")
            print("uciok", flush=True)
        elif cmd == "setoption":
            if len(parts) >= 5 and parts[1].lower() == "name" and parts[3].lower() == "value":
                name, val_str = parts[2].lower(), parts[4]
                try:
                    val = int(val_str)
                except ValueError:
                    print(f"[uci] bad setoption value for {parts[2]}: {val_str}", file=sys.stderr, flush=True)
                    continue
                if name == "steps":
                    args.steps = max(1, min(128, val))
                elif name == "correctionrounds":
                    args.correction_rounds = max(0, min(32, val))
                elif name == "samples":
                    args.n_samples = max(1, min(64, val))
        elif cmd == "isready":
            ensure_loaded()
            print("readyok", flush=True)
        elif cmd == "ucinewgame":
            board = chess.Board()
        elif cmd == "position":
            try:
                board = parse_position(parts)
            except ValueError as exc:
                print(f"[uci] bad position command: {exc}", file=sys.stderr, flush=True)
        elif cmd == "go":
            net = ensure_loaded()
            if not any(board.legal_moves):
                print("bestmove 0000", flush=True)
                continue
            res = sample_move(
                net,
                board,
                mode=args.mode,
                steps=args.steps,
                correction_rounds=args.correction_rounds,
                remask_frac=args.remask_frac,
                n_samples=args.n_samples,
                temperature=args.temperature,
                step1_readout=args.step1_readout,
            )
            cp = wdl_to_cp(res.wdl_probs)
            best_uci = res.move.uci()
            pv = res.pv_moves if (res.pv_moves and res.pv_moves[0] == best_uci) else [best_uci]
            pv_str = " ".join(pv)
            print(f"info depth {len(pv)} score cp {cp} pv {pv_str}", flush=True)
            print(f"bestmove {best_uci}", flush=True)
        elif cmd == "quit":
            break


if __name__ == "__main__":
    main()

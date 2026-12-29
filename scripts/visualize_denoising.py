"""Render headless denoising animations and Blunder Doctor flips (GIF / PNG).

Uses pure matplotlib + Pillow (no Cairo/browser needed) so it runs cleanly on
TACC compute nodes.

Examples:
    # 1. Watch the model denoise a future and change its mind on A_0
    python scripts/visualize_denoising.py denoise \
        --checkpoint runs/proseco/latest.pt \
        --fen "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4" \
        --mode proseco --steps 12 --out figs/denoise.gif

    # 2. Blunder Doctor: inject a blunder move into a PV and watch t=0 repair it
    python scripts/visualize_denoising.py blunder-doctor \
        --checkpoint runs/proseco/latest.pt \
        --fen "r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4" \
        --pv "f3g5 d7d5 e4d5 c6a5" \
        --blunder "d2d3" \
        --out figs/blunder_doctor.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import chess
import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diffuchess.encoding import canonicalize_board, encode_state, mirror_move, pack_trajectory
from diffuchess.model import ChessTransformer, ModelConfig, get_best_device, strip_compile_prefix
from diffuchess.sampler import sample_move
from diffuchess.vocab import (
    BLOCK_LEN,
    MASK_ID,
    MOVE_SLOT,
    PIECE_ORDER,
    STATE_LEN,
    id_to_move,
    move_to_id,
)

UNICODE_PIECES = {
    (chess.PAWN, chess.WHITE): "P",
    (chess.KNIGHT, chess.WHITE): "N",
    (chess.BISHOP, chess.WHITE): "B",
    (chess.ROOK, chess.WHITE): "R",
    (chess.QUEEN, chess.WHITE): "Q",
    (chess.KING, chess.WHITE): "K",
    (chess.PAWN, chess.BLACK): "p",
    (chess.KNIGHT, chess.BLACK): "n",
    (chess.BISHOP, chess.BLACK): "b",
    (chess.ROOK, chess.BLACK): "r",
    (chess.QUEEN, chess.BLACK): "q",
    (chess.KING, chess.BLACK): "k",
}

GLYPHS = {
    "P": "\u2659", "N": "\u2658", "B": "\u2657", "R": "\u2656", "Q": "\u2655", "K": "\u2654",
    "p": "\u265f", "n": "\u265e", "b": "\u265d", "r": "\u265c", "q": "\u265b", "k": "\u265a",
}


def load_model(ckpt_path: Path, device: torch.device) -> ChessTransformer:
    data = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfig.from_dict(data["config"])
    model = ChessTransformer(cfg).to(device)
    model.load_state_dict(strip_compile_prefix(data["model"]))
    model.eval()
    return model


def _draw_state_tokens(
    ax,
    state_tokens: list[int],
    title: str,
    arrow: tuple[str, str] | None = None,
    flipped: bool = False,
) -> None:
    """Draw a 67-token board slice; masked squares render as cool slate tiles."""
    light = "#eeeed2"
    dark = "#769656"
    mask_bg = "#cbd5e1"

    ax.clear()
    for sq in range(64):
        file_idx = chess.square_file(sq)
        rank_idx = chess.square_rank(sq)
        disp_rank = 7 - rank_idx if flipped else rank_idx
        tok = int(state_tokens[sq])

        if tok == MASK_ID:
            color = mask_bg
        else:
            color = light if (file_idx + disp_rank) % 2 == 1 else dark

        ax.add_patch(mpatches.Rectangle((file_idx, disp_rank), 1, 1, facecolor=color, edgecolor="none"))

        if tok == MASK_ID:
            ax.text(file_idx + 0.5, disp_rank + 0.5, "?", ha="center", va="center", fontsize=11, color="#475569")
        elif 1 <= tok < len(PIECE_ORDER):
            piece = PIECE_ORDER[tok]
            assert piece is not None
            # Un-mirror piece color to match original board coordinates.
            disp_color = (not piece.color) if flipped else piece.color
            sym = UNICODE_PIECES[(piece.piece_type, disp_color)]
            fg = "#111827" if disp_color == chess.BLACK else "#f8fafc"
            # Render dark outline around white glyphs so they stay readable on light squares.
            if disp_color == chess.WHITE:
                ax.text(file_idx + 0.5, disp_rank + 0.5, GLYPHS[sym], ha="center", va="center", fontsize=18, color="#111827")
                ax.text(file_idx + 0.5, disp_rank + 0.5, GLYPHS[sym], ha="center", va="center", fontsize=16, color=fg)
            else:
                ax.text(file_idx + 0.5, disp_rank + 0.5, GLYPHS[sym], ha="center", va="center", fontsize=17, color=fg)

    if arrow is not None:
        uci, a_color = arrow
        try:
            mv = chess.Move.from_uci(uci)
            sf, sr = chess.square_file(mv.from_square), chess.square_rank(mv.from_square)
            df, dr = chess.square_file(mv.to_square), chess.square_rank(mv.to_square)
            sr = 7 - sr if flipped else sr
            dr = 7 - dr if flipped else dr
            ax.annotate(
                "",
                xy=(df + 0.5, dr + 0.5),
                xytext=(sf + 0.5, sr + 0.5),
                arrowprops=dict(arrowstyle="-|>", color=a_color, lw=2.8, mutation_scale=15),
            )
        except ValueError:
            pass

    ax.set_xlim(0, 8)
    ax.set_ylim(0, 8)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=10, fontweight="bold")


def _format_move_tok(tok: int, flipped: bool) -> str:
    if tok == MASK_ID:
        return "[MASK]"
    try:
        mv = id_to_move(tok)
        return (mirror_move(mv) if flipped else mv).uci()
    except ValueError:
        return f"?{tok}"


def cmd_denoise(args: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt
    from PIL import Image

    device = get_best_device()
    model = load_model(args.checkpoint, device)
    board = chess.Board(args.fen)
    _, flipped = canonicalize_board(board) if model.cfg.canonicalized else (board, False)

    res = sample_move(
        model,
        board,
        mode=args.mode,
        steps=args.steps,
        correction_rounds=args.correction_rounds,
        remask_frac=args.remask_frac,
        record_trace=True,
    )

    n_plies = model.cfg.n_plies
    frames: list[Image.Image] = []
    n_frames = min(len(res.draft_history), len(res.a0_history))
    if n_frames == 0:
        raise SystemExit("no frames recorded to visualize (ensure --steps >= 1)")

    for step_idx in range(n_frames):
        seq = res.draft_history[step_idx]
        top_probs = res.a0_history[step_idx]

        fig, axes = plt.subplots(1, n_plies + 1, figsize=(3.2 * (n_plies + 1), 3.6), dpi=120)
        for ply in range(n_plies):
            start = ply * BLOCK_LEN
            s_toks = seq[start : start + STATE_LEN]
            mv_tok = seq[start + MOVE_SLOT]
            mv_str = _format_move_tok(mv_tok, flipped)
            label = f"S_{ply} -> {mv_str}" if ply == 0 else f"Imagined S_{ply} -> {mv_str}"
            arrow = None
            if mv_tok != MASK_ID and mv_str != "[MASK]" and not mv_str.startswith("?"):
                try:
                    raw_mv = id_to_move(mv_tok).uci()
                    arrow = (raw_mv, "#16a34a" if ply % 2 == 0 else "#dc2626")
                except ValueError:
                    pass
            _draw_state_tokens(axes[ply], s_toks, label, arrow=arrow, flipped=flipped)

        # Bar chart of top-5 legal A_0 probabilities at this denoising step.
        bar_ax = axes[-1]
        moves = [
            (mirror_move(chess.Move.from_uci(u)).uci() if flipped else u)
            for u in top_probs.keys()
        ]
        vals = list(top_probs.values())
        bar_ax.barh(moves[::-1], vals[::-1], color="#2563eb")
        bar_ax.set_xlim(0, 1.0)
        bar_ax.set_title(f"Step {step_idx + 1}/{n_frames} A_0 probs", fontsize=10, fontweight="bold")
        bar_ax.tick_params(axis="y", labelsize=9)

        fig.suptitle(f"diffuchess ({args.mode}) — step {step_idx + 1}/{n_frames}", fontsize=11)
        fig.tight_layout()
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()
        frames.append(Image.fromarray(buf))
        plt.close(fig)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.suffix.lower() == ".gif":
        # Pause longer on the final denoised frame.
        durations = [args.frame_ms] * len(frames)
        if durations:
            durations[-1] = args.frame_ms * 4
        frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=durations, loop=0)
    else:
        frames[-1].save(args.out)
    print(f"[viz] saved {len(frames)} frames to {args.out} (chosen move: {res.move.uci()})")


@torch.no_grad()
def cmd_blunder_doctor(args: argparse.Namespace) -> None:
    import matplotlib.pyplot as plt

    device = get_best_device()
    model = load_model(args.checkpoint, device)
    board = chess.Board(args.fen)
    pv_moves = args.pv.split()
    packed, flipped = pack_trajectory(board, pv_moves, n_plies=model.cfg.n_plies, canonicalize=model.cfg.canonicalized)

    try:
        blunder_mv = chess.Move.from_uci(args.blunder)
    except ValueError as exc:
        raise SystemExit(f"invalid UCI blunder move {args.blunder!r}: {exc}") from exc
    if blunder_mv not in board.legal_moves:
        raise SystemExit(f"blunder move {args.blunder} is not legal in {args.fen}")

    work_board, _ = canonicalize_board(board) if model.cfg.canonicalized else (board, False)
    blunder_canon = mirror_move(blunder_mv) if flipped else blunder_mv

    # Avoid leaking the un-blundered PV future: put the blunder in A_0, push it
    # to construct a consistent S_1, and mask the remaining future A_1..A_{H-1}.
    corrupted = packed.copy().astype(np.int64)
    corrupted[STATE_LEN] = move_to_id(blunder_canon)
    if model.cfg.n_plies > 1:
        after_blunder = work_board.copy(stack=False)
        after_blunder.push(blunder_canon)
        corrupted[BLOCK_LEN : BLOCK_LEN + STATE_LEN] = encode_state(after_blunder)
        corrupted[BLOCK_LEN + MOVE_SLOT :] = MASK_ID

    x_in = torch.from_numpy(corrupted).unsqueeze(0).to(device=device, dtype=torch.long)
    t_zero = torch.zeros(1, dtype=torch.float32, device=device)
    logits, _ = model(x_in, t=t_zero, is_causal=False)
    masked_logits = model.mask_invalid_logits(logits[:, STATE_LEN:, :], start_pos=STATE_LEN)
    fixed_fut = masked_logits[0].argmax(dim=-1).cpu().numpy()

    legal = list(work_board.legal_moves)
    legal_ids = torch.tensor([move_to_id(m) for m in legal], device=device)
    a0_scores = F.softmax(masked_logits[0, 0, legal_ids].float(), dim=-1)
    best_legal = legal[int(a0_scores.argmax().item())]
    fixed_move_uci = (mirror_move(best_legal) if flipped else best_legal).uci()

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.8), dpi=140)
    _draw_state_tokens(
        axes[0],
        corrupted[:STATE_LEN].tolist(),
        f"Input (A_0 blunder, rest masked): {args.blunder}",
        arrow=(blunder_canon.uci(), "#dc2626"),
        flipped=flipped,
    )
    _draw_state_tokens(
        axes[1],
        corrupted[:STATE_LEN].tolist(),
        f"Repaired (t=0): {fixed_move_uci} (true: {pv_moves[0]})",
        arrow=(best_legal.uci(), "#16a34a"),
        flipped=flipped,
    )
    a0_changed = int(fixed_fut[0]) != int(corrupted[STATE_LEN])
    n_changed = int((fixed_fut != corrupted[STATE_LEN:]).sum())
    fig.suptitle(
        f"Blunder Doctor (consistent S_1, A_1+ masked) — {n_changed} tokens revised (A_0 changed={a0_changed})",
        fontsize=10.5,
        fontweight="bold",
    )
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out)
    plt.close(fig)
    print(
        f"[viz] saved {args.out}: blunder={args.blunder} -> repaired={fixed_move_uci} "
        f"(true={pv_moves[0]}, a0_raw_changed={a0_changed})"
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Visualize diffuchess denoising and self-correction.")
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("denoise", help="Render animated denoising GIF or final PNG.")
    d.add_argument("--checkpoint", type=Path, required=True)
    d.add_argument("--fen", required=True)
    d.add_argument("--mode", default="proseco")
    d.add_argument("--steps", type=int, default=12)
    d.add_argument("--correction-rounds", type=int, default=2)
    d.add_argument("--remask-frac", type=float, default=0.25)
    d.add_argument("--frame-ms", type=int, default=450)
    d.add_argument("--out", type=Path, default=Path("figs/denoise.gif"))

    b = sub.add_parser("blunder-doctor", help="Render a before/after Blunder Doctor repair.")
    b.add_argument("--checkpoint", type=Path, required=True)
    b.add_argument("--fen", required=True)
    b.add_argument("--pv", required=True, help="Space-separated true PV moves (at least n_plies)")
    b.add_argument("--blunder", required=True, help="Legal blunder UCI move to inject at ply 0")
    b.add_argument("--out", type=Path, default=Path("figs/blunder_doctor.png"))

    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.cmd == "denoise":
        cmd_denoise(args)
    elif args.cmd == "blunder-doctor":
        cmd_blunder_doctor(args)


if __name__ == "__main__":
    main()

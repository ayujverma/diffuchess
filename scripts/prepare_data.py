"""Stream Lichess eval and puzzle archives into memory-mapped training shards.

Avoids decompressing multi-GB .zst archives to disk. Reads directly from
`lichess_db_eval.jsonl.zst` (already annotated with Stockfish NNUE PVs) and
`lichess_db_puzzle.csv.zst` (rated, forcing tactical lines), applies root
color canonicalization, deduplicates positions by board key, and holds out a
deterministic puzzle split for evaluation.

Example:
    python scripts/prepare_data.py \
        --eval-zst data/raw/lichess_db_eval.jsonl.zst \
        --puzzle-zst data/raw/lichess_db_puzzle.csv.zst \
        --out-dir data/shards/v1 \
        --max-evals 5000000 \
        --max-puzzles 600000 \
        --val-puzzles 25000 \
        --min-depth 16 \
        --n-plies 4
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path
from typing import Iterator

import chess
import numpy as np
import zstandard as zstd

# Allow running directly as `python scripts/prepare_data.py`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diffuchess.encoding import pack_trajectory
from diffuchess.vocab import BLOCK_LEN

MATE_CP = 1000.0


def open_text_stream(path: Path) -> io.TextIOWrapper:
    """Open either a .zst compressed file or a plain text file for streaming."""
    if path.suffix == ".zst":
        fh = path.open("rb")
        dctx = zstd.ZstdDecompressor()
        reader = dctx.stream_reader(fh)
        return io.TextIOWrapper(reader, encoding="utf-8", errors="replace")
    return path.open("r", encoding="utf-8", errors="replace")


def pv_score_to_cp(pv: dict) -> float:
    """Convert a Lichess eval PV dict (cp or mate) to clipped White-perspective cp."""
    if "cp" in pv and pv["cp"] is not None:
        return float(max(-MATE_CP, min(MATE_CP, pv["cp"])))
    if "mate" in pv and pv["mate"] is not None:
        mate = int(pv["mate"])
        if mate > 0:
            return MATE_CP
        if mate < 0:
            return -MATE_CP
    return 0.0


def board_phase(board: chess.Board) -> str:
    n_pieces = len(board.piece_map())
    if n_pieces >= 26:
        return "opening"
    if n_pieces <= 12:
        return "endgame"
    return "middlegame"


def dedup_key(board: chess.Board) -> str:
    """Board position key ignoring move clocks so transpositions dedup cleanly."""
    parts = board.fen().split(" ")
    return " ".join(parts[:4])


def is_val_puzzle(puzzle_id: str, val_fraction_bps: int = 500) -> bool:
    """Deterministic split (default 5%) so train and eval never overlap across runs."""
    digest = hashlib.blake2b(puzzle_id.encode("utf-8"), digest_size=4).digest()
    bucket = int.from_bytes(digest, "little") % 10000
    return bucket < val_fraction_bps


def iter_eval_rows(
    path: Path,
    min_depth: int,
    n_plies: int,
    max_rows: int,
) -> Iterator[tuple[chess.Board, list[str], float, float, str]]:
    """Yield (board, pv_moves, cp_white, cp_gap, phase) from Lichess eval JSONL."""
    yielded = 0
    with open_text_stream(path) as stream:
        for line in stream:
            if max_rows > 0 and yielded >= max_rows:
                break
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue

            evals = rec.get("evals") or []
            if not evals:
                continue
            best_eval = max(evals, key=lambda e: (e.get("depth", 0), e.get("knodes", 0)))
            if best_eval.get("depth", 0) < min_depth:
                continue

            pvs = best_eval.get("pvs") or []
            if not pvs:
                continue
            pv0_line = pvs[0].get("line", "").strip()
            if not pv0_line:
                continue
            pv_moves = pv0_line.split()
            if len(pv_moves) < n_plies:
                continue

            fen = rec.get("fen")
            if not fen:
                continue
            try:
                board = chess.Board(fen)
            except ValueError:
                continue

            cp0 = pv_score_to_cp(pvs[0])
            cp_gap = -1.0
            if len(pvs) >= 2:
                cp1 = pv_score_to_cp(pvs[1])
                cp_gap = abs(cp0 - cp1)

            yielded += 1
            yield board, pv_moves[:n_plies], cp0, cp_gap, board_phase(board)


def iter_puzzle_rows(
    path: Path,
    n_plies: int,
) -> Iterator[tuple[str, chess.Board, list[str], int, str]]:
    """Yield (puzzle_id, start_board, solution_moves, rating, themes).

    Note: In Lichess puzzles, column `FEN` is BEFORE the opponent's blunder,
    so we push `Moves[0]` first to obtain the position presented to the solver.
    """
    with open_text_stream(path) as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            pid = row.get("PuzzleId", "")
            fen = row.get("FEN", "")
            moves_str = row.get("Moves", "").strip()
            if not pid or not fen or not moves_str:
                continue
            raw_moves = moves_str.split()
            # Need 1 blunder move + at least 1 solution move for eval (n_plies+1 for train).
            if len(raw_moves) < 2:
                continue
            try:
                board = chess.Board(fen)
                board.push_uci(raw_moves[0])
            except (ValueError, chess.IllegalMoveError):
                continue

            rating = int(row.get("Rating", 0) or 0)
            themes = row.get("Themes", "")
            yield pid, board, raw_moves[1:], rating, themes


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build diffuchess memmap shards from Lichess dumps.")
    p.add_argument("--eval-zst", type=Path, default=None, help="Path to lichess_db_eval.jsonl.zst")
    p.add_argument("--puzzle-zst", type=Path, default=None, help="Path to lichess_db_puzzle.csv.zst")
    p.add_argument("--out-dir", type=Path, required=True, help="Output directory for shards")
    p.add_argument("--n-plies", type=int, default=4)
    p.add_argument("--min-depth", type=int, default=16)
    p.add_argument("--max-evals", type=int, default=1_000_000, help="Max eval DB positions (0 = all)")
    p.add_argument("--max-puzzles", type=int, default=200_000, help="Max train puzzle positions (0 = all)")
    p.add_argument("--val-puzzles", type=int, default=25_000, help="Max held-out val puzzles JSONL")
    p.add_argument("--val-evals", type=int, default=10_000, help="Positions split off into val/ shard")
    p.add_argument("--no-canonicalize", action="store_true", help="Disable White-to-move mirroring")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _write_split(
    out_dir: Path,
    tokens: list[np.ndarray],
    cps: list[float],
    gaps: list[float],
    sources: list[int],
    meta: dict,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not tokens:
        raise RuntimeError(f"no examples collected for split {out_dir}")
    tok_arr = np.stack(tokens, axis=0).astype(np.uint16, copy=False)
    np.save(out_dir / "tokens.npy", tok_arr)
    np.save(out_dir / "cp.npy", np.asarray(cps, dtype=np.float32))
    np.save(out_dir / "cp_gap.npy", np.asarray(gaps, dtype=np.float32))
    np.save(out_dir / "source.npy", np.asarray(sources, dtype=np.uint8))
    meta = {**meta, "num_examples": int(tok_arr.shape[0]), "seq_len": int(tok_arr.shape[1])}
    with (out_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


def main() -> None:
    args = parse_args()
    if args.eval_zst is None and args.puzzle_zst is None:
        raise SystemExit("provide at least one of --eval-zst or --puzzle-zst")

    canonicalize = not args.no_canonicalize
    seen: set[str] = set()
    tokens: list[np.ndarray] = []
    cps: list[float] = []
    gaps: list[float] = []
    sources: list[int] = []
    phase_counts = {"opening": 0, "middlegame": 0, "endgame": 0}
    skipped_illegal = 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    val_puzzles_path = args.out_dir / "val_puzzles.jsonl"
    val_puzzle_count = 0
    train_puzzle_count = 0

    # Reserve puzzle positions first so we guarantee zero leakage into train.
    val_puzzle_fens: set[str] = set()
    if args.puzzle_zst is not None:
        print(f"[prepare] reading puzzles from {args.puzzle_zst} ...")
        with val_puzzles_path.open("w", encoding="utf-8") as vf:
            for pid, board, sol_moves, rating, themes in iter_puzzle_rows(args.puzzle_zst, args.n_plies):
                key = dedup_key(board)
                if is_val_puzzle(pid):
                    if val_puzzle_count < args.val_puzzles:
                        val_puzzle_fens.add(key)
                        vf.write(
                            json.dumps(
                                {
                                    "id": pid,
                                    "fen": board.fen(),
                                    "solution_moves": sol_moves,
                                    "rating": rating,
                                    "themes": themes,
                                }
                            )
                            + "\n"
                        )
                        val_puzzle_count += 1
                    continue

                if args.max_puzzles > 0 and train_puzzle_count >= args.max_puzzles:
                    continue
                if len(sol_moves) < args.n_plies or key in seen:
                    continue
                try:
                    packed, flipped = pack_trajectory(board, sol_moves, n_plies=args.n_plies, canonicalize=canonicalize)
                except ValueError:
                    skipped_illegal += 1
                    continue

                seen.add(key)
                # Puzzles are winning tactics for the solver side (S_0).
                tokens.append(packed)
                cps.append(500.0)
                gaps.append(-1.0)
                sources.append(1)
                phase_counts[board_phase(board)] += 1
                train_puzzle_count += 1
                if train_puzzle_count % 100_000 == 0:
                    print(f"[prepare]   puzzles kept: {train_puzzle_count:,} (val: {val_puzzle_count:,})")

    eval_count = 0
    if args.eval_zst is not None:
        print(f"[prepare] reading evals from {args.eval_zst} (min_depth={args.min_depth}) ...")
        for board, pv_moves, cp_white, cp_gap, phase in iter_eval_rows(
            args.eval_zst, min_depth=args.min_depth, n_plies=args.n_plies, max_rows=args.max_evals
        ):
            key = dedup_key(board)
            if key in seen or key in val_puzzle_fens:
                continue
            try:
                packed, flipped = pack_trajectory(board, pv_moves, n_plies=args.n_plies, canonicalize=canonicalize)
            except ValueError:
                skipped_illegal += 1
                continue

            # Lichess eval cp is White-perspective; flip sign when S_0 was mirrored from Black.
            cp_stm = -cp_white if flipped else cp_white
            seen.add(key)
            tokens.append(packed)
            cps.append(cp_stm)
            gaps.append(cp_gap)
            sources.append(0)
            phase_counts[phase] += 1
            eval_count += 1
            if eval_count % 250_000 == 0:
                print(f"[prepare]   evals kept: {eval_count:,}")

    total = len(tokens)
    if total == 0:
        raise SystemExit("zero examples survived filtering")

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(total)
    tokens = [tokens[i] for i in perm]
    cps = [cps[i] for i in perm]
    gaps = [gaps[i] for i in perm]
    sources = [sources[i] for i in perm]

    n_val = min(args.val_evals, max(1, total // 20)) if total > 20 else 0
    base_meta = {
        "n_plies": args.n_plies,
        "block_len": BLOCK_LEN,
        "min_depth": args.min_depth,
        "canonicalized": canonicalize,
        "skipped_illegal": skipped_illegal,
        "phase_counts_total": phase_counts,
        "train_puzzles_total": train_puzzle_count,
        "eval_positions_total": eval_count,
        "val_puzzles_file": str(val_puzzles_path.name) if val_puzzle_count > 0 else None,
        "val_puzzles_count": val_puzzle_count,
    }

    if n_val > 0:
        _write_split(args.out_dir / "val", tokens[:n_val], cps[:n_val], gaps[:n_val], sources[:n_val], base_meta)
        _write_split(args.out_dir / "train", tokens[n_val:], cps[n_val:], gaps[n_val:], sources[n_val:], base_meta)
    else:
        _write_split(args.out_dir / "train", tokens, cps, gaps, sources, base_meta)

    print(f"[prepare] done: total={total:,} (train={total - n_val:,}, val={n_val:,}, val_puzzles={val_puzzle_count:,})")
    print(f"[prepare] phases={phase_counts} skipped_illegal={skipped_illegal}")


if __name__ == "__main__":
    main()

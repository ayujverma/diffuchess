"""Stream Lichess eval and puzzle archives into memory-mapped training shards.

Streams directly from `.zst` archives without decompressing them to disk, and
buffers examples in fixed-size numpy chunks (rather than millions of Python
array objects) so RAM stays low even at 10M-50M positions.

Example:
    python scripts/prepare_data.py \
        --eval-zst data/raw/lichess_db_eval.jsonl.zst \
        --puzzle-zst data/raw/lichess_db_puzzle.csv.zst \
        --out-dir data/shards/v1 \
        --max-evals 10000000 \
        --max-puzzles 1000000 \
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
import time
from pathlib import Path
from typing import Iterator

import chess
import numpy as np
import zstandard as zstd

# Allow running directly as `python scripts/prepare_data.py`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diffuchess.encoding import canonicalize_board, pack_trajectory
from diffuchess.vocab import BLOCK_LEN

MATE_CP = 1000.0
CHUNK_SIZE = 250_000


def open_text_stream(path: Path) -> io.TextIOWrapper:
    """Open either a .zst compressed file or a plain text file for streaming."""
    if path.suffix == ".zst":
        fh = path.open("rb")
        dctx = zstd.ZstdDecompressor()
        reader = dctx.stream_reader(fh, read_across_frames=True)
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


def dedup_key(board: chess.Board, canonicalize: bool = True) -> bytes:
    """8-byte hash of board FEN ignoring clocks so dedup stays compact at 50M rows.

    When canonicalize=True, mirror Black-to-move positions first so color-mirrored
    twins map to the same key as the model's White-to-move training frame.
    """
    target = canonicalize_board(board)[0] if canonicalize else board
    parts = target.fen().split(" ")
    core = " ".join(parts[:4]).encode("ascii")
    return hashlib.blake2b(core, digest_size=8).digest()


def puzzle_position_keys(board: chess.Board, sol_moves: list[str], canonicalize: bool = True) -> list[bytes]:
    """Return dedup keys for a puzzle's root board plus every ply along its solution."""
    cur = board.copy(stack=False)
    keys = [dedup_key(cur, canonicalize=canonicalize)]
    for uci in sol_moves:
        try:
            mv = chess.Move.from_uci(uci)
        except ValueError:
            break
        if mv not in cur.legal_moves:
            break
        cur.push(mv)
        keys.append(dedup_key(cur, canonicalize=canonicalize))
    return keys


def is_val_puzzle(puzzle_id: str, val_fraction_bps: int = 500) -> bool:
    """Deterministic split (default 5%) so train and eval never overlap across runs."""
    digest = hashlib.blake2b(puzzle_id.encode("utf-8"), digest_size=4).digest()
    bucket = int.from_bytes(digest, "little") % 10000
    return bucket < val_fraction_bps


class _ChunkCollector:
    """Collect rows in contiguous numpy chunks instead of millions of small arrays."""

    def __init__(self, seq_len: int, chunk_size: int = CHUNK_SIZE):
        self.seq_len = seq_len
        self.chunk_size = chunk_size
        self._tok_chunks: list[np.ndarray] = []
        self._cp_chunks: list[np.ndarray] = []
        self._gap_chunks: list[np.ndarray] = []
        self._src_chunks: list[np.ndarray] = []
        self._pos = 0
        self.total = 0
        self._alloc_chunk()

    def _alloc_chunk(self) -> None:
        self._cur_tok = np.empty((self.chunk_size, self.seq_len), dtype=np.uint16)
        self._cur_cp = np.empty(self.chunk_size, dtype=np.float32)
        self._cur_gap = np.empty(self.chunk_size, dtype=np.float32)
        self._cur_src = np.empty(self.chunk_size, dtype=np.uint8)
        self._pos = 0

    def _flush(self) -> None:
        if self._pos == 0:
            return
        self._tok_chunks.append(self._cur_tok[: self._pos])
        self._cp_chunks.append(self._cur_cp[: self._pos])
        self._gap_chunks.append(self._cur_gap[: self._pos])
        self._src_chunks.append(self._cur_src[: self._pos])
        self._alloc_chunk()

    def add(self, tok: np.ndarray, cp: float, cp_gap: float, src: int) -> None:
        idx = self._pos
        self._cur_tok[idx] = tok
        self._cur_cp[idx] = cp
        self._cur_gap[idx] = cp_gap
        self._cur_src[idx] = src
        self._pos += 1
        self.total += 1
        if self._pos == self.chunk_size:
            self._flush()

    def finalize(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        self._flush()
        if not self._tok_chunks:
            raise RuntimeError("zero examples collected")
        tok = np.concatenate(self._tok_chunks, axis=0)
        self._tok_chunks.clear()
        cp = np.concatenate(self._cp_chunks, axis=0)
        self._cp_chunks.clear()
        gap = np.concatenate(self._gap_chunks, axis=0)
        self._gap_chunks.clear()
        src = np.concatenate(self._src_chunks, axis=0)
        self._src_chunks.clear()
        return tok, cp, gap, src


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


def iter_puzzle_rows(path: Path) -> Iterator[tuple[str, chess.Board, list[str], int, str]]:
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


def _write_split(
    out_dir: Path,
    tok: np.ndarray,
    cp: np.ndarray,
    gap: np.ndarray,
    src: np.ndarray,
    indices: np.ndarray,
    meta: dict,
) -> None:
    """Write a shuffled slice directly to .npy files without duplicating full arrays."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n = int(indices.shape[0])
    seq_len = int(tok.shape[1])

    tok_mm = np.lib.format.open_memmap(out_dir / "tokens.npy", mode="w+", dtype=np.uint16, shape=(n, seq_len))
    cp_mm = np.lib.format.open_memmap(out_dir / "cp.npy", mode="w+", dtype=np.float32, shape=(n,))
    gap_mm = np.lib.format.open_memmap(out_dir / "cp_gap.npy", mode="w+", dtype=np.float32, shape=(n,))
    src_mm = np.lib.format.open_memmap(out_dir / "source.npy", mode="w+", dtype=np.uint8, shape=(n,))

    step = 200_000
    for start in range(0, n, step):
        end = min(n, start + step)
        idx = indices[start:end]
        tok_mm[start:end] = tok[idx]
        cp_mm[start:end] = cp[idx]
        gap_mm[start:end] = gap[idx]
        src_mm[start:end] = src[idx]

    del tok_mm, cp_mm, gap_mm, src_mm
    meta = {**meta, "num_examples": n, "seq_len": seq_len}
    with (out_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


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


def main() -> None:
    args = parse_args()
    if args.eval_zst is None and args.puzzle_zst is None:
        raise SystemExit("provide at least one of --eval-zst or --puzzle-zst")

    t0 = time.time()
    canonicalize = not args.no_canonicalize
    seen: set[bytes] = set()
    collector = _ChunkCollector(seq_len=args.n_plies * BLOCK_LEN)
    phase_counts = {"opening": 0, "middlegame": 0, "endgame": 0}
    skipped_illegal = 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    val_puzzles_path = args.out_dir / "val_puzzles.jsonl"
    val_puzzle_count = 0
    train_puzzle_count = 0
    val_puzzle_keys: set[bytes] = set()

    # Reserve val puzzles first so we guarantee zero leakage into train.
    if args.puzzle_zst is not None:
        print(f"[prepare] reading puzzles from {args.puzzle_zst} ...", flush=True)
        with val_puzzles_path.open("w", encoding="utf-8") as vf:
            for pid, board, sol_moves, rating, themes in iter_puzzle_rows(args.puzzle_zst):
                if (
                    args.max_puzzles > 0
                    and train_puzzle_count >= args.max_puzzles
                    and val_puzzle_count >= args.val_puzzles
                ):
                    break
                key = dedup_key(board, canonicalize=canonicalize)
                if is_val_puzzle(pid):
                    if val_puzzle_count < args.val_puzzles:
                        ply_keys = puzzle_position_keys(board, sol_moves, canonicalize=canonicalize)
                        # In single-pass streaming, skip a val candidate if an earlier train
                        # puzzle's root already claimed any position along its solution line.
                        # Note: rare reverse-order case (an earlier train puzzle whose later
                        # ply S_1..S_{n_plies-1} enters a later val puzzle) would require a
                        # two-pass scan or storing all n_plies keys in `seen`.
                        if any(k in seen for k in ply_keys):
                            continue
                        val_puzzle_keys.update(ply_keys)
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
                if len(sol_moves) < args.n_plies or key in seen or key in val_puzzle_keys:
                    continue
                if val_puzzle_keys:
                    cand_keys = puzzle_position_keys(
                        board, sol_moves[: max(0, args.n_plies - 1)], canonicalize=canonicalize
                    )
                    if any(k in val_puzzle_keys for k in cand_keys):
                        continue
                try:
                    packed, _ = pack_trajectory(board, sol_moves, n_plies=args.n_plies, canonicalize=canonicalize)
                except ValueError:
                    skipped_illegal += 1
                    continue

                seen.add(key)
                collector.add(packed, cp=500.0, cp_gap=-1.0, src=1)
                phase_counts[board_phase(board)] += 1
                train_puzzle_count += 1
                if train_puzzle_count % 100_000 == 0:
                    rate = train_puzzle_count / max(time.time() - t0, 1e-6)
                    print(
                        f"[prepare]   puzzles kept: {train_puzzle_count:,} (val: {val_puzzle_count:,}) "
                        f"{rate:,.0f} rows/s",
                        flush=True,
                    )

    eval_count = 0
    if args.eval_zst is not None:
        t_eval = time.time()
        print(f"[prepare] reading evals from {args.eval_zst} (min_depth={args.min_depth}) ...", flush=True)
        for board, pv_moves, cp_white, cp_gap, phase in iter_eval_rows(
            args.eval_zst, min_depth=args.min_depth, n_plies=args.n_plies, max_rows=args.max_evals
        ):
            key = dedup_key(board, canonicalize=canonicalize)
            if key in seen or key in val_puzzle_keys:
                continue
            if val_puzzle_keys:
                cand_keys = puzzle_position_keys(
                    board, pv_moves[: max(0, args.n_plies - 1)], canonicalize=canonicalize
                )
                if any(k in val_puzzle_keys for k in cand_keys):
                    continue
            try:
                packed, _ = pack_trajectory(board, pv_moves, n_plies=args.n_plies, canonicalize=canonicalize)
            except ValueError:
                skipped_illegal += 1
                continue

            # Lichess eval cp is White-perspective; convert to side-to-move even if --no-canonicalize.
            cp_stm = -cp_white if board.turn == chess.BLACK else cp_white
            seen.add(key)
            collector.add(packed, cp=cp_stm, cp_gap=cp_gap, src=0)
            phase_counts[phase] += 1
            eval_count += 1
            if eval_count % 250_000 == 0:
                rate = eval_count / max(time.time() - t_eval, 1e-6)
                print(f"[prepare]   evals kept: {eval_count:,} ({rate:,.0f} rows/s)", flush=True)

    if collector.total == 0:
        raise SystemExit("zero examples survived filtering")

    seen.clear()
    val_puzzle_keys.clear()
    tok, cp, gap, src = collector.finalize()
    total = int(tok.shape[0])

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(total)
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
        "val_puzzles_file": val_puzzles_path.name if val_puzzle_count > 0 else None,
        "val_puzzles_count": val_puzzle_count,
    }

    if n_val > 0:
        _write_split(args.out_dir / "val", tok, cp, gap, src, perm[:n_val], base_meta)
        _write_split(args.out_dir / "train", tok, cp, gap, src, perm[n_val:], base_meta)
    else:
        _write_split(args.out_dir / "train", tok, cp, gap, src, perm, base_meta)

    elapsed = time.time() - t0
    print(
        f"[prepare] done in {elapsed:.1f}s: total={total:,} (train={total - n_val:,}, "
        f"val={n_val:,}, val_puzzles={val_puzzle_count:,})",
        flush=True,
    )
    print(f"[prepare] phases={phase_counts} skipped_illegal={skipped_illegal}", flush=True)


if __name__ == "__main__":
    main()

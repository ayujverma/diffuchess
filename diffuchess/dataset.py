"""Memory-mapped dataset reader for pre-packed chess trajectory shards.

Each shard directory produced by `scripts/prepare_data.py` contains:
    tokens.npy   : uint16  [N, n_plies * 68]
    cp.npy       : float32 [N]  (side-to-move centipawn eval, clipped to [-1000, 1000])
    cp_gap.npy   : float32 [N]  (top-2 MultiPV gap in cp, or -1 if unavailable)
    source.npy   : uint8   [N]  (0 = lichess eval db, 1 = lichess puzzle)
    meta.json    : dataset settings and phase/source counts
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


def cp_to_wdl_class(cp: float, draw_margin: float = 100.0) -> int:
    """Convert side-to-move centipawn eval to WDL class (0=loss, 1=draw, 2=win).

    Boundary values are inclusive for win/loss: cp >= draw_margin -> 2,
    cp <= -draw_margin -> 0, strictly between -> 1.
    """
    if cp >= draw_margin:
        return 2
    if cp <= -draw_margin:
        return 0
    return 1


class TrajectoryShardDataset(Dataset):
    """Lightweight memmap-backed dataset so multi-million-row shards use minimal RAM."""

    def __init__(self, shard_dir: str | Path, draw_margin: float = 100.0, in_memory: bool = False):
        self.shard_dir = Path(shard_dir)
        meta_path = self.shard_dir / "meta.json"
        if meta_path.exists():
            with meta_path.open("r", encoding="utf-8") as f:
                self.meta = json.load(f)
        else:
            self.meta = {}

        mmap_mode = None if in_memory else "r"
        self.tokens = np.load(self.shard_dir / "tokens.npy", mmap_mode=mmap_mode)
        cp_path = self.shard_dir / "cp.npy"
        self.cp = np.load(cp_path, mmap_mode=mmap_mode) if cp_path.exists() else None
        gap_path = self.shard_dir / "cp_gap.npy"
        self.cp_gap = np.load(gap_path, mmap_mode=mmap_mode) if gap_path.exists() else None
        src_path = self.shard_dir / "source.npy"
        self.source = np.load(src_path, mmap_mode=mmap_mode) if src_path.exists() else None

        self.draw_margin = draw_margin
        self.seq_len = int(self.tokens.shape[1])

    def __len__(self) -> int:
        return int(self.tokens.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        # Copy the single row out of the read-only memmap before wrapping as a Tensor.
        tok = torch.from_numpy(np.array(self.tokens[idx], dtype=np.int64, copy=True))
        item: dict[str, torch.Tensor] = {"tokens": tok}

        if self.cp is not None:
            cp_val = float(self.cp[idx])
            item["cp"] = torch.tensor(cp_val, dtype=torch.float32)
            item["wdl"] = torch.tensor(cp_to_wdl_class(cp_val, self.draw_margin), dtype=torch.long)
        else:
            item["cp"] = torch.tensor(0.0, dtype=torch.float32)
            item["wdl"] = torch.tensor(-100, dtype=torch.long)

        return item

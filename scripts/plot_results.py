"""Generate blog-ready matplotlib figures from training logs and eval JSONs.

Example:
    python scripts/plot_results.py \
        --runs runs/ar/metrics.jsonl runs/mdm/metrics.jsonl runs/proseco/metrics.jsonl \
        --puzzles results/puzzles_*.json \
        --out-dir figs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def plot_training_curves(run_paths: list[Path], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(10.5, 4.0), dpi=150)
    for rp in run_paths:
        rows = _read_jsonl(rp)
        val_rows = [r for r in rows if r.get("split") == "val"]
        train_rows = [r for r in rows if r.get("split") == "train"]
        use_rows = val_rows if val_rows else train_rows
        if not use_rows:
            continue
        label = rp.parent.name
        steps = [r["step"] for r in use_rows]
        losses = [r.get("mdm_ce", r.get("ce", r.get("total", 0.0))) for r in use_rows]
        accs = [r.get("a0_acc", 0.0) for r in use_rows]
        marker = "o" if len(steps) <= 5 else None
        ax_loss.plot(steps, losses, label=label, lw=2.0, marker=marker)
        ax_acc.plot(steps, accs, label=label, lw=2.0, marker=marker)

    ax_loss.set_title("Loss vs. Step")
    ax_loss.set_xlabel("Step")
    ax_loss.set_ylabel("CE loss (mode-specific)")
    ax_loss.grid(alpha=0.25)
    ax_loss.legend()

    ax_acc.set_title("Root Move (A_0) Accuracy vs. Step")
    ax_acc.set_xlabel("Step")
    ax_acc.set_ylabel("Accuracy")
    ax_acc.grid(alpha=0.25)
    ax_acc.legend()

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[plot] saved {out_path}")


def plot_puzzle_comparisons(json_paths: list[Path], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = [json.loads(p.read_text(encoding="utf-8")) for p in json_paths]
    labels = [
        f"{r['mode']}{' (s1)' if r.get('step1_readout') else ''}"
        + (f" x{r['n_samples']}" if r.get("n_samples", 1) > 1 else "")
        for r in records
    ]
    first_acc = [r["first_move_acc"] * 100.0 for r in records]
    full_acc = [r["full_puzzle_acc"] * 100.0 for r in records]

    x = range(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(max(7.5, 1.3 * len(labels)), 4.2), dpi=150)
    ax.bar([i - width / 2 for i in x], first_acc, width, label="First-move acc", color="#2563eb")
    ax.bar([i + width / 2 for i in x], full_acc, width, label="Full puzzle solved", color="#16a34a")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=9)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Lichess Puzzle Accuracy by Decoding / Correction Method")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[plot] saved {out_path}")


def plot_imagination_fidelity(json_paths: list[Path], out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax_mv, ax_st) = plt.subplots(1, 2, figsize=(10.0, 3.9), dpi=150)
    for p in json_paths:
        r = json.loads(p.read_text(encoding="utf-8"))
        label = (
            f"{r['mode']}{' (s1)' if r.get('step1_readout') else ''}"
            + (f" x{r['n_samples']}" if r.get("n_samples", 1) > 1 else "")
        )
        mv = [v * 100.0 for v in r["ply_move_legal_rate"]]
        st = [v * 100.0 for v in r["ply_state_exact_rate"]]
        ax_mv.plot(range(len(mv)), mv, marker="o", label=label)
        ax_st.plot(range(1, 1 + len(st)), st, marker="o", label=label)

    ax_mv.set_title("Imagined Move Legality by Ply")
    ax_mv.set_xlabel("Ply")
    ax_mv.set_ylabel("Legal (%)")
    ax_mv.set_ylim(0, 105)
    ax_mv.grid(alpha=0.25)
    ax_mv.legend(fontsize=8)

    ax_st.set_title("Exact Board Transition Match by Ply")
    ax_st.set_xlabel("Future State Ply")
    ax_st.set_ylabel("Exact Match (%)")
    ax_st.set_ylim(0, 105)
    ax_st.grid(alpha=0.25)
    ax_st.legend(fontsize=8)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    print(f"[plot] saved {out_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate figures from diffuchess logs and evals.")
    p.add_argument("--runs", type=Path, nargs="*", default=[], help="metrics.jsonl files")
    p.add_argument("--puzzles", type=Path, nargs="*", default=[], help="eval_puzzles.py JSON outputs")
    p.add_argument("--out-dir", type=Path, default=Path("figs"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.runs:
        plot_training_curves(args.runs, args.out_dir / "training_curves.png")
    if args.puzzles:
        plot_puzzle_comparisons(args.puzzles, args.out_dir / "puzzle_comparison.png")
        plot_imagination_fidelity(args.puzzles, args.out_dir / "imagination_fidelity.png")


if __name__ == "__main__":
    main()

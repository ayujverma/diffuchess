"""Unified trainer for AR baseline, masked diffusion, and ProSeCo self-correction.

Single GPU:
    python scripts/train.py --data-dir data/shards/v1 --out-dir runs/mdm_50m --mode mdm

Multi-GPU DDP on TACC:
    torchrun --standalone --nproc_per_node=4 scripts/train.py \
        --data-dir data/shards/v1 --out-dir runs/mdm_100m --mode mdm \
        --d-model 768 --n-layers 12 --n-heads 12 --ffn-dim 2048 --bf16

Fine-tune ProSeCo on top of an existing masked diffusion checkpoint:
    python scripts/train.py --data-dir data/shards/v1 --out-dir runs/proseco_50m \
        --mode proseco --init-from runs/mdm_50m/latest.pt --lr 1e-4 --max-steps 20000
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Callable

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diffuchess.dataset import TrajectoryShardDataset
from diffuchess.model import ChessTransformer, ModelConfig, get_best_device, strip_compile_prefix
from diffuchess.vocab import BLOCK_LEN, MASK_ID, STATE_LEN, VOCAB_SIZE


def setup_ddp() -> tuple[bool, int, int, torch.device]:
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device("cuda", local_rank)
        else:
            device = torch.device("cpu")
        return True, rank, world_size, device
    return False, 0, 1, get_best_device()


def cleanup_ddp(is_ddp: bool) -> None:
    if is_ddp and dist.is_initialized():
        dist.destroy_process_group()


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    raw = model.module if isinstance(model, DDP) else model
    if hasattr(raw, "_orig_mod"):
        raw = raw._orig_mod
    return raw


def lambda_weight(t: torch.Tensor, schedule: str) -> torch.Tensor:
    """Time-dependent loss weight per example (t=1 is fully masked, t=0 is clean).

    DiffuSearch found linear down-weighting of noisier examples outperformed
    both uniform and reciprocal 1/t weights; we clamp at 0.05 so heavily masked
    batches still push signal into A_0.
    """
    if schedule == "uniform":
        return torch.ones_like(t)
    if schedule == "linear":
        return (1.0 - t).clamp(min=0.05)
    if schedule == "reciprocal":
        # Clamping t at 0.05 bounds the reciprocal weight to <= 20.0.
        return 1.0 / t.clamp(min=0.05)
    raise ValueError(f"unknown lambda schedule: {schedule}")


def get_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step < warmup_steps:
        return max_lr * float(step + 1) / float(max(1, warmup_steps))
    if step >= total_steps:
        return min_lr
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_lr + coeff * (max_lr - min_lr)


def compute_batch_loss(
    model: torch.nn.Module,
    tokens: torch.Tensor,
    wdl_targets: torch.Tensor,
    mode: str,
    lambda_schedule: str,
    a0_weight: float,
    move_weight: float,
    wdl_weight: float,
    proseco_weight: float,
    proseco_temp: float,
    pass1_backward_fn: Callable[[torch.Tensor], None] | None = None,
    mask_strategy: str = "independent",
    full_mask_prob: float = 0.0,
    wdl_t_min: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute training loss for one batch under mode in {'ar', 'mdm', 'proseco'}.

    When `mask_strategy='causal_a0'`, any row whose root move A_0 is masked also
    masks all future tokens S_1..A_{H-1} so the model cannot cheat by reading
    A_0 backwards from leaked S_1 squares. `full_mask_prob` forces t=1.0 on a
    fraction of rows, and `wdl_t_min` restricts auxiliary WDL loss to rows with
    t >= wdl_t_min (avoiding bidirectional future peeking at low t).

    When `pass1_backward_fn` is provided in `proseco` mode, Pass 1's loss
    (including auxiliary WDL loss) is passed to `pass1_backward_fn` before
    Pass 2's forward pass so Pass 1 activations are freed immediately (halving
    peak VRAM on 40 GB GPUs). The returned tensor is then Pass 2's scaled loss.
    """
    bsz, seq_len = tokens.shape
    device = tokens.device
    fut_len = seq_len - STATE_LEN
    raw_model = _unwrap_model(model)

    # Upweight move tokens (only ~2% of future positions) relative to board squares.
    # Note: a0_weight overrides move_weight at index 0 rather than multiplying it.
    pos_weights = torch.ones(fut_len, device=device, dtype=torch.float32)
    if move_weight != 1.0:
        pos_weights[::BLOCK_LEN] = move_weight
    if a0_weight != 1.0:
        pos_weights[0] = a0_weight

    has_wdl = wdl_weight > 0.0 and bool((wdl_targets != -100).any().item())

    if mode == "ar":
        logits, wdl_logits = model(tokens, t=None, is_causal=True)
        # Position i predicts token i+1, so slice logits [66:-1] against targets [67:].
        pred_logits = raw_model.mask_invalid_logits(logits[:, STATE_LEN - 1 : -1, :], start_pos=STATE_LEN)
        targets = tokens[:, STATE_LEN:]
        per_tok = F.cross_entropy(
            pred_logits.float().reshape(-1, VOCAB_SIZE),
            targets.reshape(-1),
            reduction="none",
        ).view(bsz, fut_len)
        main_loss = (per_tok * pos_weights.unsqueeze(0)).sum() / (bsz * pos_weights.sum())
        # Greedy token match over all valid move-slot tokens (not restricted to legal_moves).
        a0_acc = (pred_logits[:, 0, :].argmax(dim=-1) == targets[:, 0]).float().mean()
        metrics = {"ce": float(main_loss.detach()), "a0_acc": float(a0_acc.detach())}
    else:
        t = torch.rand(bsz, device=device).clamp(min=1e-3, max=1.0)
        if full_mask_prob > 0.0:
            force_full = torch.rand(bsz, device=device) < full_mask_prob
            if force_full.any():
                t = torch.where(force_full, torch.ones_like(t), t)
        is_masked = torch.rand((bsz, fut_len), device=device) < t.unsqueeze(1)
        if full_mask_prob > 0.0:
            is_masked[t >= 1.0, :] = True
        if mask_strategy == "causal_a0":
            # Whenever A_0 is masked, hide S_1..A_{H-1} too so A_0 gradients
            # always train pure chess planning P(A_0 | S_0), not spot-the-difference.
            a0_masked_rows = is_masked[:, 0]
            if a0_masked_rows.any():
                is_masked[a0_masked_rows, 1:] = True
        elif mask_strategy != "independent":
            raise ValueError(f"unknown mask_strategy {mask_strategy!r}")
        # Guarantee at least one masked token per sequence so CE never divides by 0.
        empty_rows = ~is_masked.any(dim=1)
        if empty_rows.any():
            is_masked[empty_rows, 0] = True
            if mask_strategy == "causal_a0":
                is_masked[empty_rows, 1:] = True

        z_t = tokens.clone()
        z_t[:, STATE_LEN:][is_masked] = MASK_ID

        pass1_ctx = (
            model.no_sync()
            if (mode == "proseco" and pass1_backward_fn is not None and isinstance(model, DDP))
            else contextlib.nullcontext()
        )
        with pass1_ctx:
            logits_1, wdl_logits = model(z_t, t=t, is_causal=False)
            pred_1 = raw_model.mask_invalid_logits(logits_1[:, STATE_LEN:, :], start_pos=STATE_LEN)
            targets = tokens[:, STATE_LEN:]

            per_tok = F.cross_entropy(
                pred_1.float().reshape(-1, VOCAB_SIZE),
                targets.reshape(-1),
                reduction="none",
            ).view(bsz, fut_len)

            tok_w = is_masked.float() * pos_weights.unsqueeze(0)
            row_loss = (per_tok * tok_w).sum(dim=1) / tok_w.sum(dim=1).clamp(min=1.0)
            w_t = lambda_weight(t, lambda_schedule)
            mdm_loss = (row_loss * w_t).sum() / w_t.sum().clamp(min=1e-6)

            metrics: dict[str, float] = {"mdm_ce": float(mdm_loss.detach())}
            # Greedy token match over all valid move-slot tokens (not restricted to legal_moves).
            # Skip logging when no row matches the mask so averages stay unbiased.
            a0_mask = is_masked[:, 0]
            if a0_mask.any():
                a0_acc = (pred_1[a0_mask, 0, :].argmax(dim=-1) == targets[a0_mask, 0]).float().mean()
                metrics["a0_acc"] = float(a0_acc.detach())
            # Honest apples-to-apples metric vs AR: A_0 accuracy when S_1..A_{H-1} are ALL masked.
            full_fut_mask = is_masked.all(dim=1)
            if full_fut_mask.any():
                a0_acc_full = (
                    pred_1[full_fut_mask, 0, :].argmax(dim=-1) == targets[full_fut_mask, 0]
                ).float().mean()
                metrics["a0_acc_full"] = float(a0_acc_full.detach())

            pass1_loss = mdm_loss
            if has_wdl:
                if wdl_t_min > 0.0:
                    wdl_eligible = (t >= wdl_t_min) & (wdl_targets != -100)
                    if wdl_eligible.any():
                        wdl_loss = F.cross_entropy(wdl_logits[wdl_eligible].float(), wdl_targets[wdl_eligible])
                        pass1_loss = pass1_loss + wdl_weight * wdl_loss
                        metrics["wdl_ce"] = float(wdl_loss.detach())
                    else:
                        # Keep value_head connected for DDP when no row in this micro-batch qualifies.
                        pass1_loss = pass1_loss + 0.0 * wdl_logits.float().sum()
                else:
                    wdl_loss = F.cross_entropy(wdl_logits.float(), wdl_targets, ignore_index=-100)
                    pass1_loss = pass1_loss + wdl_weight * wdl_loss
                    metrics["wdl_ce"] = float(wdl_loss.detach())

            if mode == "proseco":
                # Pass 2: sample replacements from Pass 1 (detached) on masked slots,
                # keeping already-visible tokens intact, and train the same network at
                # t=0 to correct Pass 1's mistakes while preserving good tokens.
                with torch.no_grad():
                    probs = F.softmax(pred_1.float() / max(proseco_temp, 1e-6), dim=-1)
                    draft_fut = torch.multinomial(
                        probs.reshape(bsz * fut_len, VOCAB_SIZE), num_samples=1
                    ).view(bsz, fut_len)
                    x_hat = tokens.clone()
                    x_hat[:, STATE_LEN:][is_masked] = draft_fut[is_masked]
                    err_rate = (x_hat[:, STATE_LEN:] != targets).float().mean()

                split_pass1_total = 0.0
                if pass1_backward_fn is not None:
                    split_pass1_total = float(pass1_loss.detach())
                    pass1_backward_fn(pass1_loss)
                    del logits_1, pred_1, per_tok, wdl_logits, mdm_loss, pass1_loss

        if mode == "proseco":
            t_zero = torch.zeros(bsz, device=device)
            logits_2, wdl_logits_2 = model(x_hat, t=t_zero, is_causal=False)
            pred_2 = raw_model.mask_invalid_logits(logits_2[:, STATE_LEN:, :], start_pos=STATE_LEN)
            corr_per_tok = F.cross_entropy(
                pred_2.float().reshape(-1, VOCAB_SIZE),
                targets.reshape(-1),
                reduction="none",
            ).view(bsz, fut_len)
            corr_loss = (corr_per_tok * pos_weights.unsqueeze(0)).sum() / (bsz * pos_weights.sum())
            metrics["corr_ce"] = float(corr_loss.detach())
            metrics["draft_err"] = float(err_rate.detach())

            if pass1_backward_fn is not None:
                # Attach zero-weight value_head term so DDP with find_unused_parameters=True
                # still all-reduces value_head gradients accumulated during Pass 1 no_sync.
                main_loss = proseco_weight * corr_loss + 0.0 * wdl_logits_2.float().sum()
                metrics["total"] = split_pass1_total + float(main_loss.detach())
                return main_loss, metrics

            main_loss = pass1_loss + proseco_weight * corr_loss
        else:
            main_loss = pass1_loss

        metrics["total"] = float(main_loss.detach())
        return main_loss, metrics

    if has_wdl:
        wdl_loss = F.cross_entropy(wdl_logits.float(), wdl_targets, ignore_index=-100)
        main_loss = main_loss + wdl_weight * wdl_loss
        metrics["wdl_ce"] = float(wdl_loss.detach())

    metrics["total"] = float(main_loss.detach())
    return main_loss, metrics


@torch.no_grad()
def run_validation(
    model: torch.nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    args: argparse.Namespace,
    max_batches: int = 20,
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    devices = [device.index] if device.type == "cuda" and device.index is not None else []
    # Isolate and fix RNG state so validation masks are comparable across evals
    # and rank 0's training RNG does not drift relative to other DDP ranks.
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(args.seed)
        for i, batch in enumerate(val_loader):
            if i >= max_batches:
                break
            tokens = batch["tokens"].to(device, non_blocking=True)
            wdl = batch["wdl"].to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=args.bf16 and device.type == "cuda"):
                _, metrics = compute_batch_loss(
                    model,
                    tokens,
                    wdl,
                    mode=args.mode,
                    lambda_schedule=args.lambda_schedule,
                    a0_weight=args.a0_weight,
                    move_weight=args.move_weight,
                    wdl_weight=args.wdl_weight,
                    proseco_weight=args.proseco_weight,
                    proseco_temp=args.proseco_temp,
                    mask_strategy=args.mask_strategy,
                    full_mask_prob=args.full_mask_prob,
                    wdl_t_min=args.wdl_t_min,
                )
            for k, v in metrics.items():
                totals[k] = totals.get(k, 0.0) + v
                counts[k] = counts.get(k, 0) + 1
    model.train()
    return {k: v / max(1, counts[k]) for k, v in totals.items()}



def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    step: int,
    cfg: ModelConfig,
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw_model = _unwrap_model(model)
    tmp_path = path.with_name(f".{path.name}.tmp")
    torch.save(
        {
            "step": step,
            "model": raw_model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": cfg.to_dict(),
            "mode": args.mode,
            "args": vars(args),
        },
        tmp_path,
    )
    os.replace(tmp_path, path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train diffuchess AR / MDM / ProSeCo models.")
    p.add_argument("--data-dir", type=Path, required=True, help="Dir containing train/ (and optional val/)")
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--mode", choices=("ar", "mdm", "proseco"), default="mdm")

    # Model sizing
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--n-layers", type=int, default=12)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--ffn-dim", type=int, default=1408)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--use-adaln", action="store_true")

    # Loss & diffusion options
    p.add_argument("--lambda-schedule", choices=("uniform", "linear", "reciprocal"), default="linear")
    p.add_argument("--mask-strategy", choices=("independent", "causal_a0"), default="independent", help="causal_a0 hides S_1..A_{H-1} whenever A_0 is masked")
    p.add_argument("--full-mask-prob", type=float, default=0.0, help="Fraction of MDM rows forced to t=1.0 (full future masked)")
    p.add_argument("--wdl-t-min", type=float, default=0.0, help="Only apply WDL loss on MDM rows with t >= wdl_t_min")
    p.add_argument("--a0-weight", type=float, default=1.0, help="Relative weight on root move A_0 (overrides move-weight at slot 0)")
    p.add_argument("--move-weight", type=float, default=1.0, help="Relative weight on all move tokens A_0..A_{H-1}")
    p.add_argument("--wdl-weight", type=float, default=0.2, help="Aux WDL head loss weight (0 disables)")
    p.add_argument("--proseco-weight", type=float, default=1.0)
    p.add_argument("--proseco-temp", type=float, default=1.0)

    # Optimization
    p.add_argument("--batch-size", type=int, default=256, help="Micro-batch size per GPU")
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr", type=float, default=3e-5)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--warmup-steps", type=int, default=1000)
    p.add_argument("--max-steps", type=int, default=50_000)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--compile", action="store_true")
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--in-memory", action="store_true", help="Load full .npy shards into RAM (fast on 256GB nodes)")
    p.add_argument("--seed", type=int, default=42)

    # Checkpointing & logging
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--save-every", type=int, default=2500)
    p.add_argument("--resume", type=Path, default=None, help="Resume model + optimizer + step")
    p.add_argument("--init-from", type=Path, default=None, help="Load weights only (e.g. mdm -> proseco)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    is_ddp, rank, world_size, device = setup_ddp()
    is_main = rank == 0

    torch.manual_seed(args.seed + rank)
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    train_dir = args.data_dir / "train" if (args.data_dir / "train").exists() else args.data_dir
    val_dir = args.data_dir / "val"
    train_ds = TrajectoryShardDataset(train_dir, in_memory=args.in_memory)
    val_ds = TrajectoryShardDataset(val_dir, in_memory=args.in_memory) if (is_main and val_dir.exists()) else None

    n_plies = int(train_ds.meta.get("n_plies", train_ds.seq_len // BLOCK_LEN))
    canonicalized = bool(train_ds.meta.get("canonicalized", True))

    ckpt_to_load = args.resume or args.init_from
    ckpt_data = torch.load(ckpt_to_load, map_location="cpu", weights_only=False) if ckpt_to_load else None
    if ckpt_data is not None and "config" in ckpt_data:
        cfg = ModelConfig.from_dict(ckpt_data["config"])
    else:
        cfg = ModelConfig(
            vocab_size=VOCAB_SIZE,
            d_model=args.d_model,
            n_layers=args.n_layers,
            n_heads=args.n_heads,
            ffn_dim=args.ffn_dim,
            n_plies=n_plies,
            block_len=BLOCK_LEN,
            dropout=args.dropout,
            use_adaln=args.use_adaln,
            canonicalized=canonicalized,
        )

    model = ChessTransformer(cfg).to(device)
    if ckpt_data is not None:
        model.load_state_dict(strip_compile_prefix(ckpt_data["model"]))
        if is_main:
            print(f"[train] loaded weights from {ckpt_to_load}")

    if args.compile and hasattr(torch, "compile"):
        model = torch.compile(model)

    # AdamW: skip weight decay on norms and embeddings/biases.
    decay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() >= 2]
    nodecay_params = [p for n, p in model.named_parameters() if p.requires_grad and p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": args.weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=device.type == "cuda",
    )

    start_step = 0
    if args.resume is not None and ckpt_data is not None and "optimizer" in ckpt_data:
        optimizer.load_state_dict(ckpt_data["optimizer"])
        start_step = int(ckpt_data.get("step", 0))
        if is_main:
            print(f"[train] resumed optimizer at step {start_step}")

    if is_ddp:
        # find_unused_parameters=True supports ar mode (t_mlp unused) and wdl_weight=0.
        model = DDP(
            model,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=True,
        )

    sampler = (
        DistributedSampler(train_ds, num_replicas=world_size, rank=rank, shuffle=True, seed=args.seed)
        if is_ddp
        else None
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    val_loader = (
        DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))
        if val_ds is not None and is_main
        else None
    )

    if is_main:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        raw = _unwrap_model(model)
        print(
            f"[train] mode={args.mode} params={raw.num_parameters() / 1e6:.2f}M "
            f"examples={len(train_ds):,} seq_len={cfg.seq_len} world={world_size}"
        )
        with (args.out_dir / "config.json").open("w", encoding="utf-8") as f:
            json.dump({"model": cfg.to_dict(), "mode": args.mode, "args": {k: str(v) for k, v in vars(args).items()}}, f, indent=2)

    log_path = args.out_dir / "metrics.jsonl"
    data_iter = iter(train_loader)
    epoch = 0
    step = start_step
    t0 = time.time()
    running: dict[str, float] = {}
    running_counts: dict[str, int] = {}
    running_n = 0

    model.train()
    while step < args.max_steps:
        lr = get_lr(step, args.max_steps, args.warmup_steps, args.lr, args.min_lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        optimizer.zero_grad(set_to_none=True)
        step_metrics: dict[str, float] = {}
        step_counts: dict[str, int] = {}

        for micro in range(args.grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                epoch += 1
                if sampler is not None:
                    sampler.set_epoch(epoch)
                data_iter = iter(train_loader)
                batch = next(data_iter)

            tokens = batch["tokens"].to(device, non_blocking=True)
            wdl = batch["wdl"].to(device, non_blocking=True)

            # In ProSeCo mode, compute_batch_loss wraps Pass 1 forward+backward in
            # DDP.no_sync() before Pass 2's forward so activation VRAM is halved and
            # DDP runs a single all-reduce on the last micro-step.
            def _pass1_bwd(pass1_loss: torch.Tensor) -> None:
                (pass1_loss / args.grad_accum).backward()

            sync_ctx = model.no_sync() if (is_ddp and micro < args.grad_accum - 1) else contextlib.nullcontext()
            with sync_ctx:
                with torch.amp.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=args.bf16 and device.type == "cuda",
                ):
                    loss, m = compute_batch_loss(
                        model,
                        tokens,
                        wdl,
                        mode=args.mode,
                        lambda_schedule=args.lambda_schedule,
                        a0_weight=args.a0_weight,
                        move_weight=args.move_weight,
                        wdl_weight=args.wdl_weight,
                        proseco_weight=args.proseco_weight,
                        proseco_temp=args.proseco_temp,
                        pass1_backward_fn=_pass1_bwd if args.mode == "proseco" else None,
                        mask_strategy=args.mask_strategy,
                        full_mask_prob=args.full_mask_prob,
                        wdl_t_min=args.wdl_t_min,
                    )
                    (loss / args.grad_accum).backward()
            for k, v in m.items():
                step_metrics[k] = step_metrics.get(k, 0.0) + v
                step_counts[k] = step_counts.get(k, 0) + 1

        if args.grad_clip > 0:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        else:
            grad_norm = torch.zeros((), device=device)
        optimizer.step()
        step += 1

        for k, v in step_metrics.items():
            running[k] = running.get(k, 0.0) + v / step_counts[k]
            running_counts[k] = running_counts.get(k, 0) + 1
        running_n += 1

        if is_main and step % args.log_every == 0:
            elapsed = time.time() - t0
            avg = {k: v / running_counts[k] for k, v in running.items()}
            # Counts full sequence tokens (cfg.seq_len, including unpredicted root state S_0).
            tok_per_s = (running_n * args.batch_size * args.grad_accum * world_size * cfg.seq_len) / max(elapsed, 1e-6)
            msg = " ".join(f"{k}={v:.4f}" for k, v in avg.items())
            print(f"step {step:6d}/{args.max_steps} lr={lr:.2e} gnorm={float(grad_norm):.2f} {msg} tok/s={tok_per_s:,.0f}")
            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(json.dumps({"step": step, "split": "train", "lr": lr, "tok_s": tok_per_s, **avg}) + "\n")
            running.clear()
            running_counts.clear()
            running_n = 0
            t0 = time.time()

        if is_main and val_loader is not None and step % args.eval_every == 0:
            val_m = run_validation(model.module if isinstance(model, DDP) else model, val_loader, device, args)
            msg = " ".join(f"{k}={v:.4f}" for k, v in val_m.items())
            print(f"[val] step {step:6d} {msg}")
            with log_path.open("a", encoding="utf-8") as lf:
                lf.write(json.dumps({"step": step, "split": "val", **val_m}) + "\n")

        if is_main and (step % args.save_every == 0 or step == args.max_steps):
            save_checkpoint(args.out_dir / "latest.pt", model, optimizer, step, cfg, args)
            if step % (args.save_every * 4) == 0 or step == args.max_steps:
                save_checkpoint(args.out_dir / f"step_{step:06d}.pt", model, optimizer, step, cfg, args)

    cleanup_ddp(is_ddp)


if __name__ == "__main__":
    main()

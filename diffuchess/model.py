"""Shared Transformer backbone for AR, masked diffusion, and ProSeCo runs.

All three training objectives reuse the exact same architecture so comparisons
between causal generation and bidirectional denoising stay apples-to-apples:
    - AR baseline       : is_causal=True,  t=None
    - Masked diffusion  : is_causal=False, t in (0, 1]
    - ProSeCo corrector : is_causal=False, t = 0 on the draft pass

Instead of flat absolute positions 0..271, embeddings decompose into
`tok_emb + slot_emb + ply_emb`, with `slot_emb` shared across all plies so
square e4 at ply 0 and square e4 at ply 2 share the same geometric identity.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from diffuchess.vocab import BLOCK_LEN, EP_SLOT, VOCAB_SIZE, build_slot_valid_mask


def strip_compile_prefix(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip `_orig_mod.` added by `torch.compile` so checkpoints load anywhere."""
    prefix = "_orig_mod."
    if not any(k.startswith(prefix) for k in state_dict):
        return state_dict
    return {k[len(prefix) :] if k.startswith(prefix) else k: v for k, v in state_dict.items()}


def get_best_device() -> torch.device:
    """Pick CUDA (TACC A100), Apple Silicon MPS (local Mac), or CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class ModelConfig:
    vocab_size: int = VOCAB_SIZE
    d_model: int = 512
    n_layers: int = 12
    n_heads: int = 8
    ffn_dim: int = 1408
    n_plies: int = 4
    block_len: int = BLOCK_LEN
    dropout: float = 0.0
    use_adaln: bool = False
    canonicalized: bool = True

    @property
    def seq_len(self) -> int:
        return self.n_plies * self.block_len

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ModelConfig":
        valid = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in data.items() if k in valid})


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = x * torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return normed.to(x.dtype) * self.weight


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int, dropout: float = 0.0):
        super().__init__()
        self.w12 = nn.Linear(dim, 2 * hidden_dim, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, val = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(gate) * val))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError(f"d_model ({cfg.d_model}) must be divisible by n_heads ({cfg.n_heads})")
        self.n_heads = cfg.n_heads
        self.head_dim = cfg.d_model // cfg.n_heads
        self.dropout = cfg.dropout
        self.use_adaln = cfg.use_adaln

        self.norm1 = RMSNorm(cfg.d_model)
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

        self.norm2 = RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg.d_model, cfg.ffn_dim, dropout=cfg.dropout)

        if self.use_adaln:
            # DiT-style modulation; zero-initialized in ChessTransformer._init_weights
            # so blocks start as identity layers (gate1 = gate2 = 0).
            self.adaln = nn.Sequential(
                nn.SiLU(),
                nn.Linear(cfg.d_model, 6 * cfg.d_model),
            )

    def _attn(self, h: torch.Tensor, is_causal: bool) -> torch.Tensor:
        bsz, seq_len, dim = h.shape
        qkv = self.qkv(h).view(bsz, seq_len, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, dim)
        return self.out_proj(out)

    def forward(
        self,
        x: torch.Tensor,
        is_causal: bool = False,
        t_cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self.use_adaln and t_cond is not None:
            shift1, scale1, gate1, shift2, scale2, gate2 = self.adaln(t_cond).chunk(6, dim=-1)
            h = self.norm1(x) * (1.0 + scale1) + shift1
            x = x + gate1 * self._attn(h, is_causal=is_causal)
            h = self.norm2(x) * (1.0 + scale2) + shift2
            x = x + gate2 * self.mlp(h)
            return x

        x = x + self._attn(self.norm1(x), is_causal=is_causal)
        x = x + self.mlp(self.norm2(x))
        return x


class ChessTransformer(nn.Module):
    """Unified chess Transformer supporting causal AR and discrete diffusion."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        if cfg.d_model % cfg.n_heads != 0:
            raise ValueError(f"d_model ({cfg.d_model}) must be divisible by n_heads ({cfg.n_heads})")
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.slot_emb = nn.Embedding(cfg.block_len, cfg.d_model)
        self.ply_emb = nn.Embedding(cfg.n_plies, cfg.d_model)
        self.t_mlp = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.emb_drop = nn.Dropout(cfg.dropout) if cfg.dropout > 0 else nn.Identity()

        self.blocks = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.norm_out = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Lightweight WDL head on the last token of S_0 (sees the full root board
        # under both causal and bidirectional attention). Note: under bidirectional
        # diffusion training (t < 1), EP_SLOT also attends to partially unmasked
        # future PV tokens and t_cond, whereas inference reads wdl_probs at s=0 (t=1).
        self.value_head = nn.Linear(cfg.d_model, 3)

        pos = torch.arange(cfg.seq_len)
        self.register_buffer("slot_ids", pos % cfg.block_len, persistent=False)
        self.register_buffer("ply_ids", pos // cfg.block_len, persistent=False)
        self.register_buffer("slot_valid_mask", build_slot_valid_mask(), persistent=False)

        self._init_weights()

    def _init_weights(self) -> None:
        for mod in self.modules():
            if isinstance(mod, nn.Linear):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
                if mod.bias is not None:
                    nn.init.zeros_(mod.bias)
            elif isinstance(mod, nn.Embedding):
                nn.init.normal_(mod.weight, mean=0.0, std=0.02)
        if self.cfg.use_adaln:
            for blk in self.blocks:
                nn.init.zeros_(blk.adaln[1].weight)
                nn.init.zeros_(blk.adaln[1].bias)

    def _embed_timestep(self, t: torch.Tensor) -> torch.Tensor:
        # t: [B] float in [0, 1] -> [B, 1, D]
        dim = self.cfg.d_model
        half = dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
        args = t.float().unsqueeze(-1) * 1000.0 * freqs.unsqueeze(0)
        emb = torch.cat([args.sin(), args.cos()], dim=-1)
        if dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        emb = emb.to(self.tok_emb.weight.dtype)
        return self.t_mlp(emb).unsqueeze(1)

    def mask_invalid_logits(self, logits: torch.Tensor, start_pos: int = 0) -> torch.Tensor:
        """Restrict each position's logits to valid non-MASK token ids for its slot."""
        seq_len = logits.shape[1]
        slot_idx = self.slot_ids[start_pos : start_pos + seq_len]
        valid = self.slot_valid_mask[slot_idx]  # [seq_len, vocab_size]
        fill_val = torch.finfo(logits.dtype).min
        return logits.masked_fill(~valid.unsqueeze(0), fill_val)

    def forward(
        self,
        tokens: torch.Tensor,
        t: torch.Tensor | None = None,
        is_causal: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (raw_logits [B, L, V], wdl_logits [B, 3])."""
        bsz, seq_len = tokens.shape
        if seq_len != self.cfg.seq_len:
            raise ValueError(f"expected seq_len {self.cfg.seq_len}, got {seq_len}")

        h = self.tok_emb(tokens) + self.slot_emb(self.slot_ids) + self.ply_emb(self.ply_ids)
        t_cond: torch.Tensor | None = None
        if t is not None:
            t_cond = self._embed_timestep(t.view(bsz))
            if not self.cfg.use_adaln:
                h = h + t_cond

        h = self.emb_drop(h)
        for blk in self.blocks:
            h = blk(h, is_causal=is_causal, t_cond=t_cond)

        h = self.norm_out(h)
        logits = self.lm_head(h)
        wdl_logits = self.value_head(h[:, EP_SLOT])
        return logits, wdl_logits

    def num_parameters(self, trainable_only: bool = True) -> int:
        params = self.parameters()
        if trainable_only:
            return sum(p.numel() for p in params if p.requires_grad)
        return sum(p.numel() for p in params)

"""Inference samplers and self-correction strategies for diffuchess.

Supported modes:
    - ar              : greedy left-to-right rollout from S_0
    - plain           : absorbing masked diffusion, easy-first unmasking (no revision)
    - remdm           : confidence-based remasking between unmasking steps (DiffuSearch / ReMDM)
    - r2d             : random remask-and-denoise refinement loop after initial unmasking
    - proseco         : unmasking interleaved with t=0 full-sequence self-correction passes
    - verifier_soft   : python-chess flags illegal moves / mismatched squares and remasks them
    - verifier_hard   : python-chess clamps exact next-board transitions during denoising

Every sampler guarantees a legal root move A_0 (in the original board's frame)
by masking logits at the A_0 slot to `board.legal_moves`. Optional `step1_readout`
lets you test reading A_0 directly from the first denoising pass instead of the final one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import chess
import torch
import torch.nn.functional as F

from diffuchess.encoding import canonicalize_board, encode_state, mirror_move
from diffuchess.model import ChessTransformer
from diffuchess.vocab import BLOCK_LEN, MASK_ID, MOVE_SLOT, STATE_LEN, id_to_move, move_to_id


@dataclass
class SampleResult:
    move: chess.Move
    pv_moves: list[str]
    final_seq: list[int]
    wdl_probs: list[float]
    a0_history: list[dict[str, float]] = field(default_factory=list)
    draft_history: list[list[int]] = field(default_factory=list)
    verifier_remasks: int = 0


def _legal_move_distribution(
    a0_logits: torch.Tensor,
    board: chess.Board,
    top_k: int = 5,
) -> tuple[chess.Move, dict[str, float]]:
    """Mask logits to legal moves in `board` and return (best_move, top_k_probs)."""
    legal = list(board.legal_moves)
    if not legal:
        raise ValueError("cannot pick a move from a terminal position")

    legal_ids = torch.tensor([move_to_id(m) for m in legal], device=a0_logits.device, dtype=torch.long)
    scores = a0_logits.float()[legal_ids]
    probs = F.softmax(scores, dim=-1)
    best_idx = int(probs.argmax().item())

    k = min(top_k, len(legal))
    top_vals, top_idxs = torch.topk(probs, k=k)
    top_dict = {legal[int(i)].uci(): float(v) for v, i in zip(top_vals.tolist(), top_idxs.tolist())}
    return legal[best_idx], top_dict


def _extract_pv(seq_ids: list[int], root_board: chess.Board, n_plies: int, flipped: bool) -> list[str]:
    """Decode legal prefix of the model's imagined PV in the original board frame."""
    board = root_board.copy(stack=False)
    pv: list[str] = []
    for ply in range(n_plies):
        tok = seq_ids[STATE_LEN + ply * BLOCK_LEN]
        if tok == MASK_ID:
            break
        try:
            mv = id_to_move(tok)
        except ValueError:
            break
        if mv not in board.legal_moves:
            break
        board.push(mv)
        out_mv = mirror_move(mv) if flipped else mv
        pv.append(out_mv.uci())
    return pv


def _apply_verifier(
    seq: torch.Tensor,
    root_board: chess.Board,
    n_plies: int,
    hard_clamp: bool,
) -> tuple[torch.Tensor, int]:
    """Audit imagined trajectory against python-chess rules.

    In soft mode (`hard_clamp=False`), only offending tokens are reset to [MASK]
    so the model must fix them itself. In hard mode (`hard_clamp=True`), mismatched
    future state tokens are overwritten with the true board after pushing the move.
    """
    out = seq.clone()
    board = root_board.copy(stack=False)
    n_fixes = 0

    for ply in range(n_plies):
        a_pos = ply * BLOCK_LEN + MOVE_SLOT
        s_next_start = (ply + 1) * BLOCK_LEN
        tok = int(out[a_pos].item())
        if tok == MASK_ID:
            break

        try:
            mv = id_to_move(tok)
        except ValueError:
            mv = None

        if mv is None or mv not in board.legal_moves:
            out[a_pos] = MASK_ID
            n_fixes += 1
            if ply + 1 < n_plies:
                out[s_next_start:] = MASK_ID
                n_fixes += int((seq[s_next_start:] != MASK_ID).sum().item())
            break

        board.push(mv)
        if ply + 1 < n_plies:
            true_state = encode_state(board)
            for i, true_tok in enumerate(true_state):
                pos = s_next_start + i
                cur = int(out[pos].item())
                if cur != MASK_ID and cur != true_tok:
                    out[pos] = true_tok if hard_clamp else MASK_ID
                    n_fixes += 1
                elif hard_clamp and cur == MASK_ID:
                    out[pos] = true_tok
    return out, n_fixes


def _choose_tokens(
    logits_fut: torch.Tensor,
    temperature: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (chosen_ids, confidence) for future positions [B, L_fut, V]."""
    probs = F.softmax(logits_fut.float() / max(temperature, 1e-6), dim=-1)
    if temperature <= 0.0:
        conf, pred = probs.max(dim=-1)
        return pred, conf
    bsz, length, vocab = probs.shape
    sampled = torch.multinomial(probs.view(bsz * length, vocab), num_samples=1).view(bsz, length)
    conf = probs.gather(-1, sampled.unsqueeze(-1)).squeeze(-1)
    return sampled, conf


@torch.no_grad()
def _pick_move_ar(
    model: ChessTransformer,
    work_board: chess.Board,
    flipped: bool,
    temperature: float,
    record_trace: bool,
) -> SampleResult:
    cfg = model.cfg
    device = next(model.parameters()).device
    prefix = encode_state(work_board)
    x = torch.full((1, cfg.seq_len), MASK_ID, dtype=torch.long, device=device)
    x[0, :STATE_LEN] = torch.tensor(prefix, dtype=torch.long, device=device)

    wdl_probs: list[float] = []
    a0_logits_saved: torch.Tensor | None = None

    for pos in range(STATE_LEN, cfg.seq_len):
        logits, wdl = model(x, t=None, is_causal=True)
        if pos == STATE_LEN:
            wdl_probs = F.softmax(wdl[0].float(), dim=-1).tolist()
        step_logits = model.mask_invalid_logits(logits[:, pos - 1 : pos, :], start_pos=pos)[0, 0]
        if pos == STATE_LEN:
            a0_logits_saved = step_logits.clone()
            best_mv, _ = _legal_move_distribution(step_logits, work_board)
            x[0, pos] = move_to_id(best_mv) if temperature <= 0.0 else _choose_tokens(
                step_logits.view(1, 1, -1), temperature
            )[0][0, 0]
            # Keep A_0 legal even when sampling with temperature > 0.
            if id_to_move(int(x[0, pos].item())) not in work_board.legal_moves:
                x[0, pos] = move_to_id(best_mv)
        else:
            if temperature <= 0.0:
                x[0, pos] = step_logits.argmax()
            else:
                x[0, pos] = _choose_tokens(step_logits.view(1, 1, -1), temperature)[0][0, 0]

    assert a0_logits_saved is not None
    canon_move, top_dict = _legal_move_distribution(a0_logits_saved, work_board)
    out_move = mirror_move(canon_move) if flipped else canon_move
    seq_ids = x[0].tolist()
    pv = _extract_pv(seq_ids, work_board, cfg.n_plies, flipped)
    if not pv:
        pv = [out_move.uci()]
    return SampleResult(
        move=out_move,
        pv_moves=pv,
        final_seq=seq_ids,
        wdl_probs=wdl_probs,
        a0_history=[top_dict] if record_trace else [],
        draft_history=[seq_ids] if record_trace else [],
    )


@torch.no_grad()
def sample_move(
    model: ChessTransformer,
    board: chess.Board,
    mode: str = "plain",
    steps: int = 16,
    correction_rounds: int = 2,
    remask_frac: float = 0.25,
    n_samples: int = 1,
    temperature: float = 0.0,
    step1_readout: bool = False,
    record_trace: bool = False,
) -> SampleResult:
    """Pick a move for `board` using the requested decoding/correction mode.

    When `n_samples > 1`, we run N parallel rollouts in a single GPU batch and
    aggregate A_0 probabilities (majority/consensus vote). Set `temperature > 0`
    for diverse rollouts when `n_samples > 1`.
    """
    cfg = model.cfg
    device = next(model.parameters()).device

    if cfg.canonicalized:
        work_board, flipped = canonicalize_board(board)
    else:
        work_board, flipped = board.copy(stack=False), False

    if mode == "ar":
        return _pick_move_ar(model, work_board, flipped, temperature, record_trace)

    valid_modes = {"plain", "remdm", "r2d", "proseco", "verifier_soft", "verifier_hard"}
    if mode not in valid_modes:
        raise ValueError(f"unknown sampler mode {mode!r}; expected one of {sorted(valid_modes | {'ar'})}")

    fut_len = cfg.seq_len - STATE_LEN
    root_ids = torch.tensor(encode_state(work_board), dtype=torch.long, device=device)

    x = torch.full((n_samples, cfg.seq_len), MASK_ID, dtype=torch.long, device=device)
    x[:, :STATE_LEN] = root_ids.unsqueeze(0)

    eff_temp = temperature if temperature > 0.0 else (0.7 if n_samples > 1 else 0.0)
    a0_history: list[dict[str, float]] = []
    draft_history: list[list[int]] = []
    step1_a0_logits: torch.Tensor | None = None
    last_a0_logits: torch.Tensor | None = None
    wdl_probs: list[float] = []
    total_verifier_remasks = 0

    for s in range(steps):
        t_val = max(0.0, 1.0 - s / max(steps, 1))
        t = torch.full((n_samples,), t_val, dtype=torch.float32, device=device)
        logits, wdl = model(x, t=t, is_causal=False)
        masked_logits = model.mask_invalid_logits(logits[:, STATE_LEN:, :], start_pos=STATE_LEN)

        if s == 0:
            step1_a0_logits = masked_logits[:, 0, :].float().clone()
            wdl_probs = F.softmax(wdl.float(), dim=-1).mean(dim=0).tolist()
        last_a0_logits = masked_logits[:, 0, :].float().clone()

        # In verifier modes, constrain A_0 predictions to legal moves so the
        # verifier spends its budget fixing future plies instead of looping on ply 0.
        if mode in {"verifier_soft", "verifier_hard"}:
            legal_ids = torch.tensor(
                [move_to_id(m) for m in work_board.legal_moves], device=device, dtype=torch.long
            )
            a0_slice = torch.full_like(masked_logits[:, 0, :], torch.finfo(masked_logits.dtype).min)
            a0_slice[:, legal_ids] = masked_logits[:, 0, legal_ids]
            masked_logits = masked_logits.clone()
            masked_logits[:, 0, :] = a0_slice

        if record_trace:
            _, top_dict = _legal_move_distribution(masked_logits[0, 0], work_board)
            a0_history.append(top_dict)

        pred, conf = _choose_tokens(masked_logits, temperature=eff_temp)
        is_masked = x[:, STATE_LEN:] == MASK_ID

        # Reveal a proportional fraction of remaining masks, highest confidence first.
        rem_steps = steps - s
        new_fut = x[:, STATE_LEN:].clone()
        for b in range(n_samples):
            m_mask = is_masked[b]
            n_rem = int(m_mask.sum().item())
            if n_rem == 0:
                continue
            n_reveal = n_rem if rem_steps <= 1 else max(1, (n_rem + rem_steps - 1) // rem_steps)
            c_b = conf[b].clone()
            c_b[~m_mask] = -1.0
            reveal_idx = torch.topk(c_b, k=min(n_reveal, n_rem)).indices
            new_fut[b, reveal_idx] = pred[b, reveal_idx]

        # ReMDM-style confidence remasking of previously revealed tokens mid-trajectory.
        if mode == "remdm" and s < steps - 1 and remask_frac > 0.0:
            revealed = new_fut != MASK_ID
            for b in range(n_samples):
                n_rev = int(revealed[b].sum().item())
                n_drop = int(n_rev * remask_frac * (1.0 - (s + 1) / steps))
                if n_drop > 0:
                    # Re-score confidence of currently revealed tokens using current logits.
                    cur_probs = F.softmax(masked_logits[b].float(), dim=-1)
                    safe_ids = new_fut[b].clamp(max=cur_probs.size(-1) - 1)
                    tok_conf = cur_probs.gather(-1, safe_ids.unsqueeze(-1)).squeeze(-1)
                    tok_conf[~revealed[b]] = 2.0
                    drop_idx = torch.topk(tok_conf, k=n_drop, largest=False).indices
                    new_fut[b, drop_idx] = MASK_ID

        x[:, STATE_LEN:] = new_fut

        # Optional verifier audit after each unmasking step.
        if mode in {"verifier_soft", "verifier_hard"}:
            hard = mode == "verifier_hard"
            for b in range(n_samples):
                x[b], n_fix = _apply_verifier(x[b], work_board, cfg.n_plies, hard_clamp=hard)
                total_verifier_remasks += n_fix

        # ProSeCo: interleave full-sequence t=0 self-correction passes when nearly/fully revealed.
        if mode == "proseco" and correction_rounds > 0 and s >= steps // 2:
            draft = x.clone()
            still_masked = draft[:, STATE_LEN:] == MASK_ID
            if still_masked.any():
                draft[:, STATE_LEN:][still_masked] = pred[still_masked]
            t_zero = torch.zeros(n_samples, dtype=torch.float32, device=device)
            c_logits, _ = model(draft, t=t_zero, is_causal=False)
            c_masked = model.mask_invalid_logits(c_logits[:, STATE_LEN:, :], start_pos=STATE_LEN)
            c_pred = c_masked.argmax(dim=-1)
            # Only overwrite already-revealed slots; keep remaining [MASK] slots on schedule.
            keep_rev = ~still_masked
            x[:, STATE_LEN:][keep_rev] = c_pred[keep_rev]
            last_a0_logits = c_masked[:, 0, :].float().clone()

        if record_trace:
            draft_history.append(x[0].tolist())

    # Post-unmask refinement loops for ProSeCo, R2D, and verifier modes.
    if mode == "proseco":
        for _ in range(correction_rounds):
            t_zero = torch.zeros(n_samples, dtype=torch.float32, device=device)
            c_logits, _ = model(x, t=t_zero, is_causal=False)
            c_masked = model.mask_invalid_logits(c_logits[:, STATE_LEN:, :], start_pos=STATE_LEN)
            x[:, STATE_LEN:] = c_masked.argmax(dim=-1)
            last_a0_logits = c_masked[:, 0, :].float().clone()
            if record_trace:
                _, top_dict = _legal_move_distribution(c_masked[0, 0], work_board)
                a0_history.append(top_dict)
                draft_history.append(x[0].tolist())

    elif mode == "r2d":
        for r in range(correction_rounds):
            # Decay the remask rate across refinement rounds (high exploration -> polish).
            rate = max(0.05, remask_frac * (1.0 - r / max(correction_rounds, 1)))
            rmask = torch.rand((n_samples, fut_len), device=device) < rate
            x[:, STATE_LEN:][rmask] = MASK_ID
            t_r = torch.full((n_samples,), rate, dtype=torch.float32, device=device)
            r_logits, _ = model(x, t=t_r, is_causal=False)
            r_masked = model.mask_invalid_logits(r_logits[:, STATE_LEN:, :], start_pos=STATE_LEN)
            r_pred, _ = _choose_tokens(r_masked, temperature=eff_temp if r < correction_rounds - 1 else 0.0)
            x[:, STATE_LEN:][rmask] = r_pred[rmask]
            last_a0_logits = r_masked[:, 0, :].float().clone()
            if record_trace:
                _, top_dict = _legal_move_distribution(r_masked[0, 0], work_board)
                a0_history.append(top_dict)
                draft_history.append(x[0].tolist())

    elif mode in {"verifier_soft", "verifier_hard"}:
        hard = mode == "verifier_hard"
        for _ in range(correction_rounds):
            still_m = x[:, STATE_LEN:] == MASK_ID
            if not still_m.any():
                break
            frac = still_m.float().mean(dim=-1)
            v_logits, _ = model(x, t=frac, is_causal=False)
            v_masked = model.mask_invalid_logits(v_logits[:, STATE_LEN:, :], start_pos=STATE_LEN)
            v_pred = v_masked.argmax(dim=-1)
            x[:, STATE_LEN:][still_m] = v_pred[still_m]
            for b in range(n_samples):
                x[b], n_fix = _apply_verifier(x[b], work_board, cfg.n_plies, hard_clamp=hard)
                total_verifier_remasks += n_fix
            last_a0_logits = v_masked[:, 0, :].float().clone()
            if record_trace:
                _, top_dict = _legal_move_distribution(v_masked[0, 0], work_board)
                a0_history.append(top_dict)
                draft_history.append(x[0].tolist())

    # Aggregate A_0 probabilities across the parallel batch (consensus when n_samples > 1).
    read_logits = step1_a0_logits if step1_readout else last_a0_logits
    assert read_logits is not None
    if n_samples == 1:
        agg_logits = read_logits[0]
    else:
        legal = list(work_board.legal_moves)
        legal_ids = torch.tensor([move_to_id(m) for m in legal], device=device, dtype=torch.long)
        batch_probs = F.softmax(read_logits[:, legal_ids], dim=-1).mean(dim=0)
        agg_logits = torch.full_like(read_logits[0], torch.finfo(read_logits.dtype).min)
        agg_logits[legal_ids] = batch_probs.clamp(min=1e-12).log()

    canon_move, _ = _legal_move_distribution(agg_logits, work_board)
    out_move = mirror_move(canon_move) if flipped else canon_move

    # When running parallel consensus, pick a rollout whose A_0 agrees with the
    # winning move so the reported PV matches `out_move`.
    best_row = 0
    if n_samples > 1:
        canon_id = move_to_id(canon_move)
        matches = (x[:, STATE_LEN] == canon_id).nonzero(as_tuple=False).flatten()
        if matches.numel() > 0:
            row_scores = F.softmax(read_logits[matches, :], dim=-1)[:, canon_id]
            best_row = int(matches[row_scores.argmax()].item())
        else:
            best_row = int(F.softmax(read_logits, dim=-1)[:, canon_id].argmax().item())

    seq_ids = x[best_row].tolist()
    pv = _extract_pv(seq_ids, work_board, cfg.n_plies, flipped)
    if not pv:
        pv = [out_move.uci()]

    return SampleResult(
        move=out_move,
        pv_moves=pv,
        final_seq=seq_ids,
        wdl_probs=wdl_probs,
        a0_history=a0_history,
        draft_history=draft_history,
        verifier_remasks=total_verifier_remasks,
    )

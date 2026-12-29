"""Core unit tests for vocab, encoding, model, training losses, samplers, and UCI."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import chess
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diffuchess.encoding import (
    canonicalize_board,
    decode_state,
    encode_state,
    mirror_move,
    pack_trajectory,
    trajectory_legality_stats,
    unpack_trajectory,
)
from diffuchess.model import ChessTransformer, ModelConfig
from diffuchess.sampler import _apply_verifier, sample_move
from diffuchess.vocab import BLOCK_LEN, MASK_ID, MOVE_SLOT, NUM_MOVES, STATE_LEN, VOCAB_SIZE, id_to_move, move_to_id
from scripts.prepare_data import is_val_puzzle, pv_score_to_cp
from scripts.train import compute_batch_loss


def test_uci_vocab_covers_special_moves_and_random_games():
    special = ["e1g1", "e1c1", "e8g8", "e8c8", "a7a8q", "a7a8n", "h2h1b", "e5d6"]
    for uci in special:
        tid = move_to_id(uci)
        assert id_to_move(tid).uci() == uci

    rng = np.random.default_rng(0)
    board = chess.Board()
    for _ in range(120):
        legal = list(board.legal_moves)
        if not legal:
            board.reset()
            continue
        mv = legal[int(rng.integers(0, len(legal)))]
        assert id_to_move(move_to_id(mv)) == mv
        board.push(mv)

    assert VOCAB_SIZE == 96 + NUM_MOVES + 1
    assert MASK_ID == VOCAB_SIZE - 1


def test_state_roundtrip_with_castling_and_ep():
    fens = [
        chess.STARTING_FEN,
        "r3k2r/pppq1ppp/2npbn2/4p3/2B1P3/2NPBN2/PPPQ1PPP/R3K2R b Kq e3 0 8",
        "4k3/P7/8/8/8/8/8/4K3 w - - 0 40",
    ]
    for fen in fens:
        board = chess.Board(fen)
        tokens = encode_state(board)
        assert len(tokens) == STATE_LEN
        rebuilt = decode_state(tokens)
        assert rebuilt.fen().split(" ")[:4] == board.fen().split(" ")[:4]


def test_pack_and_unpack_canonicalized_black_to_move():
    # Black to move with castling rights and en passant candidate setup.
    board = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2")
    pv = ["b8c6", "f1b5", "a7a6", "b5a4"]
    packed, flipped = pack_trajectory(board, pv, n_plies=4, canonicalize=True)
    assert flipped is True
    assert packed.shape == (4 * BLOCK_LEN,)

    boards, moves = unpack_trajectory(packed, n_plies=4)
    assert boards[0].turn == chess.WHITE
    assert boards[1].turn == chess.BLACK
    assert mirror_move(moves[0]).uci() == pv[0]

    stats = trajectory_legality_stats(packed, canonicalize_board(board)[0], n_plies=4)
    assert all(stats["move_legal"])
    assert all(stats["state_exact"])


def test_model_forward_and_all_training_modes():
    cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, ffn_dim=128, n_plies=4, use_adaln=True)
    model = ChessTransformer(cfg)

    board = chess.Board()
    packed, _ = pack_trajectory(board, ["e2e4", "e7e5", "g1f3", "b8c6"], n_plies=4)
    batch = torch.from_numpy(np.stack([packed, packed], axis=0)).long()
    wdl = torch.tensor([2, 1], dtype=torch.long)

    for mode in ("ar", "mdm", "proseco"):
        loss, metrics = compute_batch_loss(
            model,
            batch,
            wdl,
            mode=mode,
            lambda_schedule="linear",
            a0_weight=1.5,
            move_weight=2.0,
            wdl_weight=0.2,
            proseco_weight=1.0,
            proseco_temp=1.0,
        )
        assert torch.isfinite(loss), f"non-finite loss in mode={mode}"
        loss.backward()
        model.zero_grad()
        assert "total" in metrics


def test_verifier_catches_phantom_piece_and_illegal_move():
    board = chess.Board()
    packed, _ = pack_trajectory(board, ["e2e4", "e7e5", "g1f3", "b8c6"], n_plies=4)
    seq = torch.from_numpy(packed.copy()).long()

    # Corrupt a single square in S_1 (phantom pawn left on e2).
    e2_pos = BLOCK_LEN + chess.E2
    seq[e2_pos] = 1  # white pawn
    soft_out, soft_fixes = _apply_verifier(seq, board, n_plies=4, hard_clamp=False)
    assert soft_fixes >= 1
    assert int(soft_out[e2_pos]) == MASK_ID

    hard_out, hard_fixes = _apply_verifier(seq, board, n_plies=4, hard_clamp=True)
    assert hard_fixes >= 1
    assert int(hard_out[e2_pos]) == 0  # empty square restored

    # Corrupt A_1 to an illegal move.
    seq_bad = torch.from_numpy(packed.copy()).long()
    seq_bad[BLOCK_LEN + MOVE_SLOT] = move_to_id("e1e8")
    out_bad, bad_fixes = _apply_verifier(seq_bad, board, n_plies=4, hard_clamp=False)
    assert bad_fixes >= 1
    assert int(out_bad[BLOCK_LEN + MOVE_SLOT]) == MASK_ID
    assert (out_bad[2 * BLOCK_LEN :] == MASK_ID).all()


@pytest.mark.parametrize("mode", ["ar", "plain", "remdm", "r2d", "proseco", "verifier_soft", "verifier_hard"])
def test_all_samplers_return_legal_move(mode):
    cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, ffn_dim=128, n_plies=4)
    model = ChessTransformer(cfg)
    model.eval()
    board = chess.Board("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4")
    res = sample_move(model, board, mode=mode, steps=4, correction_rounds=1, record_trace=True)
    assert res.move in board.legal_moves
    assert len(res.wdl_probs) == 3
    assert len(res.a0_history) >= 1


def test_parallel_consensus_and_step1_readout():
    cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, ffn_dim=128, n_plies=4)
    model = ChessTransformer(cfg)
    model.eval()
    board = chess.Board()
    res = sample_move(model, board, mode="plain", steps=4, n_samples=4, temperature=0.8, step1_readout=True)
    assert res.move in board.legal_moves


def test_prepare_helpers_and_uci_roundtrip(tmp_path: Path):
    assert pv_score_to_cp({"mate": 3}) == 1000.0
    assert pv_score_to_cp({"mate": -2}) == -1000.0
    assert pv_score_to_cp({"cp": 42}) == 42.0
    assert is_val_puzzle("abc123") == is_val_puzzle("abc123")

    ckpt = tmp_path / "tiny.pt"
    cfg = ModelConfig(d_model=32, n_layers=1, n_heads=4, ffn_dim=64, n_plies=4)
    model = ChessTransformer(cfg)
    torch.save({"step": 1, "model": model.state_dict(), "config": cfg.to_dict()}, ckpt)

    cmds = "\n".join(
        [
            "uci",
            "isready",
            "position startpos moves e2e4 e7e5",
            "go",
            "quit",
        ]
    ) + "\n"
    proc = subprocess.run(
        [sys.executable, "scripts/uci_engine.py", "--checkpoint", str(ckpt), "--mode", "plain", "--steps", "2"],
        input=cmds,
        text=True,
        capture_output=True,
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    assert "uciok" in lines
    assert "readyok" in lines
    best_line = next(ln for ln in lines if ln.startswith("bestmove "))
    mv_uci = best_line.split()[1]
    check_board = chess.Board()
    check_board.push_uci("e2e4")
    check_board.push_uci("e7e5")
    assert chess.Move.from_uci(mv_uci) in check_board.legal_moves


def test_strip_compile_prefix_and_consensus_pv_match():
    from diffuchess.model import strip_compile_prefix

    cfg = ModelConfig(d_model=32, n_layers=1, n_heads=4, ffn_dim=64, n_plies=4)
    model = ChessTransformer(cfg)
    prefixed = {f"_orig_mod.{k}": v for k, v in model.state_dict().items()}
    clean = strip_compile_prefix(prefixed)
    assert not any(k.startswith("_orig_mod.") for k in clean)
    model.load_state_dict(clean)

    # Parallel consensus PV (if non-empty) should start with the chosen move.
    model.eval()
    board = chess.Board()
    res = sample_move(model, board, mode="plain", steps=3, n_samples=8, temperature=1.0)
    assert res.move in board.legal_moves
    assert len(res.pv_moves) >= 1
    assert res.pv_moves[0] == res.move.uci()


def test_chunk_collector_and_dedup_hash():
    from scripts.prepare_data import _ChunkCollector, dedup_key

    b1 = chess.Board()
    b2 = chess.Board()
    b2.halfmove_clock = 5
    assert dedup_key(b1) == dedup_key(b2)
    assert isinstance(dedup_key(b1), bytes)

    packed, _ = pack_trajectory(b1, ["e2e4", "e7e5", "g1f3", "b8c6"], n_plies=4)
    col = _ChunkCollector(seq_len=4 * BLOCK_LEN, chunk_size=2)
    for i in range(5):
        col.add(packed, cp=float(i), cp_gap=10.0, src=0)
    tok, cp, gap, src = col.finalize()
    assert tok.shape == (5, 4 * BLOCK_LEN)
    assert cp.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert gap.shape == (5,)
    assert src.shape == (5,)


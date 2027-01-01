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
    # Black to move with castling rights (no en passant square).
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
    from scripts.prepare_data import _ChunkCollector, dedup_key, puzzle_position_keys

    b1 = chess.Board()
    b2 = chess.Board()
    b2.halfmove_clock = 5
    assert dedup_key(b1) == dedup_key(b2)
    assert isinstance(dedup_key(b1), bytes)

    # Color-mirrored twins should collide when canonicalize=True, and stay distinct otherwise.
    mirrored = b1.mirror()
    assert dedup_key(b1, canonicalize=True) == dedup_key(mirrored, canonicalize=True)
    assert dedup_key(b1, canonicalize=False) != dedup_key(mirrored, canonicalize=False)

    # puzzle_position_keys should include root plus every reachable ply along the solution.
    sol = ["e2e4", "e7e5", "g1f3", "b8c6"]
    keys = puzzle_position_keys(b1, sol, canonicalize=True)
    assert len(keys) == len(sol) + 1
    after_e4 = b1.copy()
    after_e4.push_uci("e2e4")
    assert dedup_key(after_e4, canonicalize=True) in keys

    packed, _ = pack_trajectory(b1, sol, n_plies=4)
    col = _ChunkCollector(seq_len=4 * BLOCK_LEN, chunk_size=2)
    for i in range(5):
        col.add(packed, cp=float(i), cp_gap=10.0, src=0)
    tok, cp, gap, src = col.finalize()
    assert tok.shape == (5, 4 * BLOCK_LEN)
    assert cp.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert gap.shape == (5,)
    assert src.shape == (5,)


def test_prepare_data_blocks_mirrored_and_later_val_puzzle_plies(tmp_path: Path):
    # Pick a puzzle id that hashes into the deterministic 5% val split.
    val_pid = next(f"p{i}" for i in range(500) if is_val_puzzle(f"p{i}"))
    train_pid = next(f"t{i}" for i in range(500) if not is_val_puzzle(f"t{i}"))

    # Root is Black-to-move after the blunder move (e2e4); solver plays e7e5, g1f3, b8c6, f1b5.
    start = chess.Board()
    blunder = chess.Move.from_uci("e2e4")
    pre_blunder_fen = start.fen()
    after_blunder = start.copy()
    after_blunder.push(blunder)
    # Build a clean valid puzzle line starting from after_blunder (Black to move).
    sol_from_val = ["e7e5", "g1f3", "b8c6", "f1b5"]
    after_2 = after_blunder.copy()
    after_2.push_uci("e7e5")
    after_2.push_uci("g1f3")

    puzzle_csv = tmp_path / "puzzles.csv"
    # Lichess CSV schema: PuzzleId,FEN,Moves,Rating,RatingDeviation,Popularity,NbPlays,Themes,...
    # Moves[0] is opponent's blunder pushed onto FEN before the puzzle starts.
    rows = [
        f"{val_pid},{pre_blunder_fen},e2e4 {' '.join(sol_from_val)},1500,75,90,100,fork,https://lichess.org/x",
        # Mirrored twin under a train puzzle ID must be blocked by canonicalized val_puzzle_keys.
        f"{train_pid},{start.mirror().fen()},e7e5 e2e4 g8f6 b1c3 f8b4,1500,75,90,100,fork,https://lichess.org/y",
    ]
    puzzle_csv.write_text("PuzzleId,FEN,Moves,Rating,RatingDeviation,Popularity,NbPlays,Themes,GameUrl\n" + "\n".join(rows) + "\n")

    eval_jsonl = tmp_path / "evals.jsonl"
    kept_board = chess.Board("rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1")
    eval_rows = [
        # Later ply of the val puzzle must be blocked.
        {"fen": after_2.fen(), "evals": [{"depth": 20, "pvs": [{"cp": 30, "line": "b8c6 f1b5 a7a6 b5a4"}]}]},
        # Unrelated position must be kept.
        {"fen": kept_board.fen(), "evals": [{"depth": 20, "pvs": [{"cp": -20, "line": "d7d5 c2c4 e7e6 g1f3"}]}]},
    ]
    eval_jsonl.write_text("\n".join(json.dumps(r) for r in eval_rows) + "\n")

    out_dir = tmp_path / "shards"
    subprocess.run(
        [
            sys.executable,
            "scripts/prepare_data.py",
            "--puzzle-zst",
            str(puzzle_csv),
            "--eval-zst",
            str(eval_jsonl),
            "--out-dir",
            str(out_dir),
            "--max-puzzles",
            "10",
            "--max-evals",
            "10",
            "--val-puzzles",
            "10",
            "--val-evals",
            "0",
        ],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    meta = json.loads((out_dir / "train" / "meta.json").read_text())
    assert meta["val_puzzles_count"] == 1
    assert meta["train_puzzles_total"] == 0
    assert meta["eval_positions_total"] == 1


def test_choose_tokens_greedy_confidence_unscaled():
    from diffuchess.sampler import _choose_tokens

    logits = torch.tensor([[[1.0, 0.99, 0.0], [10.0, 0.0, 0.0]]])
    pred, conf = _choose_tokens(logits, temperature=0.0)
    assert pred.tolist() == [[0, 0]]
    assert float(conf[0, 0]) < 0.6
    assert float(conf[0, 1]) > 0.99
    assert float(conf[0, 1]) > float(conf[0, 0])


def test_draw_state_tokens_flipped_preserves_piece_colors():
    from scripts.visualize_denoising import GLYPHS, _draw_state_tokens

    class _FakeAx:
        def __init__(self):
            self.texts = []

        def clear(self):
            self.texts.clear()

        def add_patch(self, _patch):
            pass

        def text(self, x, y, s, **_kwargs):
            self.texts.append((x, y, s))

        def annotate(self, *_args, **_kwargs):
            pass

        def set_xlim(self, *_args):
            pass

        def set_ylim(self, *_args):
            pass

        def set_xticks(self, *_args):
            pass

        def set_yticks(self, *_args):
            pass

        def set_aspect(self, *_args):
            pass

        def set_title(self, *_args, **_kwargs):
            pass

    board = chess.Board("4k3/8/8/8/8/8/8/4K3 b - - 0 1")
    canon, flipped = canonicalize_board(board)
    assert flipped is True

    ax = _FakeAx()
    _draw_state_tokens(ax, encode_state(canon), "test", flipped=True)
    # Real Black king sits on e8 (y=7.5); real White king sits on e1 (y=0.5).
    e8_glyphs = [s for x, y, s in ax.texts if x == 4.5 and y == 7.5]
    e1_glyphs = [s for x, y, s in ax.texts if x == 4.5 and y == 0.5]
    assert GLYPHS["k"] in e8_glyphs
    assert GLYPHS["K"] in e1_glyphs


def test_ar_temperature_pv_matches_move():
    torch.manual_seed(0)
    cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, ffn_dim=128, n_plies=4)
    model = ChessTransformer(cfg)
    model.eval()
    board = chess.Board("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2")
    for _ in range(5):
        res = sample_move(model, board, mode="ar", temperature=0.8)
        assert res.move in board.legal_moves
        assert len(res.pv_moves) >= 1
        assert res.pv_moves[0] == res.move.uci()


def test_prepare_data_no_canonicalize_cp_sign(tmp_path: Path):
    # Black to move with White-perspective cp=+150 -> side-to-move cp must be -150.
    eval_jsonl = tmp_path / "evals.jsonl"
    rec = {
        "fen": "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1",
        "evals": [{"depth": 20, "pvs": [{"cp": 150, "line": "e7e5 g1f3 b8c6 f1b5"}]}],
    }
    eval_jsonl.write_text(json.dumps(rec) + "\n")
    out_dir = tmp_path / "shards"
    subprocess.run(
        [
            sys.executable,
            "scripts/prepare_data.py",
            "--eval-zst",
            str(eval_jsonl),
            "--out-dir",
            str(out_dir),
            "--no-canonicalize",
            "--val-evals",
            "0",
        ],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    cp = np.load(out_dir / "train" / "cp.npy")
    assert cp.tolist() == [-150.0]


def test_eval_puzzles_and_analyze_deviation_guards(tmp_path: Path):
    ckpt = tmp_path / "tiny.pt"
    cfg = ModelConfig(d_model=32, n_layers=1, n_heads=4, ffn_dim=64, n_plies=4)
    model = ChessTransformer(cfg)
    torch.save({"step": 1, "model": model.state_dict(), "config": cfg.to_dict()}, ckpt)

    # Blank line and empty solution_moves must be skipped without counting as solved.
    puzzles_path = tmp_path / "puzzles.jsonl"
    puzzles_path.write_text(
        "\n"
        + json.dumps({"id": "empty", "fen": chess.STARTING_FEN, "solution_moves": [], "rating": 1500})
        + "\n"
        + json.dumps({"id": "ok", "fen": chess.STARTING_FEN, "solution_moves": ["e2e4", "e7e5"], "rating": 1500})
        + "\n"
    )
    eval_out = tmp_path / "eval.json"
    subprocess.run(
        [
            sys.executable,
            "scripts/eval_puzzles.py",
            "--checkpoint",
            str(ckpt),
            "--puzzles",
            str(puzzles_path),
            "--mode",
            "plain",
            "--steps",
            "2",
            "--out-json",
            str(eval_out),
        ],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    rep = json.loads(eval_out.read_text())
    assert rep["total_puzzles"] == 1
    assert "remask_frac" in rep and "temperature" in rep
    assert "first_acc" in rep["by_rating"]["1200-1599"]

    # Truncated game at max_plies=2 must be recorded as unfinished, not draw.
    dev_out = tmp_path / "dev.json"
    subprocess.run(
        [
            sys.executable,
            "scripts/analyze_deviation.py",
            "--checkpoint",
            str(ckpt),
            "--opponent",
            "random",
            "--mode",
            "plain",
            "--steps",
            "2",
            "--games",
            "1",
            "--max-plies",
            "2",
            "--out-json",
            str(dev_out),
        ],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
    )
    dev = json.loads(dev_out.read_text())
    assert dev["unfinished"] == 1
    assert dev["draws"] == 0
    assert dev["finished_games"] == 0
    assert dev["score_rate"] is None


def test_proseco_backward_finite_nonzero_grads():
    torch.manual_seed(0)
    cfg = ModelConfig(d_model=64, n_layers=2, n_heads=4, ffn_dim=128, n_plies=4)
    model = ChessTransformer(cfg)
    board = chess.Board()
    packed, _ = pack_trajectory(board, ["e2e4", "e7e5", "g1f3", "b8c6"], n_plies=4)
    batch = torch.from_numpy(np.stack([packed, packed], axis=0)).long()
    wdl = torch.tensor([2, 1], dtype=torch.long)

    loss, metrics = compute_batch_loss(
        model,
        batch,
        wdl,
        mode="proseco",
        lambda_schedule="linear",
        a0_weight=12.0,
        move_weight=6.0,
        wdl_weight=0.2,
        proseco_weight=1.0,
        proseco_temp=1.0,
    )
    assert torch.isfinite(loss)
    assert "corr_ce" in metrics and "draft_err" in metrics
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    assert any(g.abs().sum().item() > 0 for g in grads)


def test_v2_causal_a0_masking_and_wdl_t_min():
    torch.manual_seed(0)
    cfg = ModelConfig(d_model=32, n_layers=1, n_heads=4, ffn_dim=64, n_plies=4)
    model = ChessTransformer(cfg)
    board = chess.Board()
    packed, _ = pack_trajectory(board, ["e2e4", "e7e5", "g1f3", "b8c6"], n_plies=4)
    batch = torch.from_numpy(np.stack([packed] * 4, axis=0)).long()
    wdl = torch.tensor([2, 1, 0, 2], dtype=torch.long)

    # Intercept tokens passed into model.forward to verify causal_a0 invariant.
    seen_inputs: list[torch.Tensor] = []
    orig_forward = model.forward

    def _spy(tokens, t=None, is_causal=False):
        seen_inputs.append(tokens.detach().clone())
        return orig_forward(tokens, t=t, is_causal=is_causal)

    model.forward = _spy  # type: ignore[method-assign]
    loss, metrics = compute_batch_loss(
        model,
        batch,
        wdl,
        mode="mdm",
        lambda_schedule="linear",
        a0_weight=24.0,
        move_weight=6.0,
        wdl_weight=0.2,
        proseco_weight=1.0,
        proseco_temp=1.0,
        mask_strategy="causal_a0",
        full_mask_prob=0.5,
        wdl_t_min=0.99,
    )
    assert torch.isfinite(loss)
    loss.backward()
    z_t = seen_inputs[-1]
    a0_masked = z_t[:, STATE_LEN] == MASK_ID
    assert a0_masked.any()
    assert (z_t[a0_masked, STATE_LEN + 1 :] == MASK_ID).all()
    assert "a0_acc_full" in metrics

    # With full_mask_prob=1.0 and wdl_t_min=0.99, every row is fully masked and wdl_ce is logged.
    loss_full, m_full = compute_batch_loss(
        model,
        batch,
        wdl,
        mode="mdm",
        lambda_schedule="linear",
        a0_weight=24.0,
        move_weight=6.0,
        wdl_weight=0.2,
        proseco_weight=1.0,
        proseco_temp=1.0,
        mask_strategy="causal_a0",
        full_mask_prob=1.0,
        wdl_t_min=0.99,
    )
    assert torch.isfinite(loss_full)
    assert "wdl_ce" in m_full and "a0_acc_full" in m_full
    assert (seen_inputs[-1][:, STATE_LEN:] == MASK_ID).all()

    # With wdl_t_min=2.0 (unreachable), wdl_ce is omitted without breaking backward.
    model.zero_grad()
    loss_nowdl, m_nowdl = compute_batch_loss(
        model,
        batch,
        wdl,
        mode="mdm",
        lambda_schedule="linear",
        a0_weight=24.0,
        move_weight=6.0,
        wdl_weight=0.2,
        proseco_weight=1.0,
        proseco_temp=1.0,
        mask_strategy="causal_a0",
        wdl_t_min=2.0,
    )
    assert "wdl_ce" not in m_nowdl
    loss_nowdl.backward()


def test_v2_move_first_and_remdm_reveal_conf():
    torch.manual_seed(0)
    cfg = ModelConfig(d_model=32, n_layers=1, n_heads=4, ffn_dim=64, n_plies=4)
    model = ChessTransformer(cfg)
    model.eval()
    board = chess.Board()

    # move_first must commit A_0 on step 0 (already unmasked in draft_history[0]).
    res_mf = sample_move(model, board, mode="plain", steps=4, move_first=True, record_trace=True)
    assert res_mf.move in board.legal_moves
    assert res_mf.draft_history[0][STATE_LEN] != MASK_ID
    assert id_to_move(res_mf.draft_history[0][STATE_LEN]) in board.legal_moves

    # remdm with remask_by="reveal_conf" must return a legal move and reject bad values.
    res_rc = sample_move(model, board, mode="remdm", steps=4, remask_frac=0.3, remask_by="reveal_conf")
    assert res_rc.move in board.legal_moves
    with pytest.raises(ValueError, match="remask_by"):
        sample_move(model, board, mode="remdm", steps=2, remask_by="bad")


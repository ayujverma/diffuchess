"""Board state encoding, root color canonicalization, and PV trajectory packing.

We canonicalize every training example once at the root so S_0 is always
White-to-move (via `board.mirror()`, which flips ranks, swaps piece colors,
turn, castling rights, and en passant rank). Subsequent plies S_1, S_2, ...
are NOT re-mirrored, so the packed trajectory remains a true alternating
chess game where every transition S_k + A_k -> S_{k+1} is exact.
"""

from __future__ import annotations

from typing import Sequence

import chess
import numpy as np

from diffuchess.vocab import (
    BLOCK_LEN,
    CASTLE_OFFSET,
    CASTLE_SLOT,
    EP_OFFSET,
    EP_SLOT,
    MOVE_SLOT,
    PIECE_OFFSET,
    PIECE_ORDER,
    PIECE_TO_IDX,
    STATE_LEN,
    TURN_OFFSET,
    TURN_SLOT,
    id_to_move,
    move_to_id,
)


def mirror_move(move: chess.Move) -> chess.Move:
    """Mirror a move vertically to match `board.mirror()`."""
    return chess.Move(
        chess.square_mirror(move.from_square),
        chess.square_mirror(move.to_square),
        promotion=move.promotion,
    )


def canonicalize_board(board: chess.Board) -> tuple[chess.Board, bool]:
    """Return (white_to_move_board, was_flipped)."""
    if board.turn == chess.WHITE:
        return board.copy(stack=False), False
    return board.mirror(), True


def castling_bitmask(board: chess.Board) -> int:
    """Pack castling rights into 0..15 (K=1, Q=2, k=4, q=8)."""
    bits = 0
    if board.has_kingside_castling_rights(chess.WHITE):
        bits |= 1
    if board.has_queenside_castling_rights(chess.WHITE):
        bits |= 2
    if board.has_kingside_castling_rights(chess.BLACK):
        bits |= 4
    if board.has_queenside_castling_rights(chess.BLACK):
        bits |= 8
    return bits


def encode_state(board: chess.Board) -> list[int]:
    """Encode a board position into STATE_LEN = 67 vocabulary token ids."""
    tokens = [PIECE_OFFSET] * STATE_LEN
    for sq, piece in board.piece_map().items():
        tokens[sq] = PIECE_OFFSET + PIECE_TO_IDX[(piece.piece_type, piece.color)]

    tokens[TURN_SLOT] = TURN_OFFSET + (0 if board.turn == chess.WHITE else 1)
    tokens[CASTLE_SLOT] = CASTLE_OFFSET + castling_bitmask(board)
    ep = 64 if board.ep_square is None else board.ep_square
    tokens[EP_SLOT] = EP_OFFSET + ep
    return tokens


def decode_state(tokens: Sequence[int]) -> chess.Board:
    """Reconstruct a chess.Board from STATE_LEN = 67 token ids.

    Raises ValueError if any token falls outside its slot's valid vocabulary
    range. Note: chess-legality consistency is NOT enforced — `set_castling_fen`
    accepts impossible castling rights (e.g. missing king/rook, which
    `castling_bitmask()` then reports as 0) and `ep_square` accepts any square.
    """
    if len(tokens) != STATE_LEN:
        raise ValueError(f"expected {STATE_LEN} state tokens, got {len(tokens)}")

    board = chess.Board.empty()
    for sq in range(64):
        idx = int(tokens[sq]) - PIECE_OFFSET
        if not (0 <= idx < len(PIECE_ORDER)):
            raise ValueError(f"invalid piece token {tokens[sq]} at square {sq}")
        piece = PIECE_ORDER[idx]
        if piece is not None:
            board.set_piece_at(sq, piece)

    turn_idx = int(tokens[TURN_SLOT]) - TURN_OFFSET
    if turn_idx not in (0, 1):
        raise ValueError(f"invalid turn token {tokens[TURN_SLOT]}")
    board.turn = chess.WHITE if turn_idx == 0 else chess.BLACK

    castle_idx = int(tokens[CASTLE_SLOT]) - CASTLE_OFFSET
    if not (0 <= castle_idx < 16):
        raise ValueError(f"invalid castling token {tokens[CASTLE_SLOT]}")
    fen_castle = ""
    if castle_idx & 1:
        fen_castle += "K"
    if castle_idx & 2:
        fen_castle += "Q"
    if castle_idx & 4:
        fen_castle += "k"
    if castle_idx & 8:
        fen_castle += "q"
    board.set_castling_fen(fen_castle or "-")

    ep_idx = int(tokens[EP_SLOT]) - EP_OFFSET
    if not (0 <= ep_idx <= 64):
        raise ValueError(f"invalid en passant token {tokens[EP_SLOT]}")
    board.ep_square = None if ep_idx == 64 else ep_idx
    return board


def pack_trajectory(
    root_board: chess.Board,
    pv_moves: Sequence[chess.Move | str],
    n_plies: int = 4,
    canonicalize: bool = True,
) -> tuple[np.ndarray, bool]:
    """Pack [S_0, A_0, S_1, A_1, ..., S_{H-1}, A_{H-1}] into uint16 tokens.

    Returns (tokens[n_plies * BLOCK_LEN], was_flipped).
    Raises ValueError if the PV is shorter than n_plies or contains an illegal move.
    """
    if len(pv_moves) < n_plies:
        raise ValueError(f"PV has {len(pv_moves)} moves, need {n_plies}")

    if canonicalize:
        board, flipped = canonicalize_board(root_board)
    else:
        board, flipped = root_board.copy(stack=False), False

    out = np.empty(n_plies * BLOCK_LEN, dtype=np.uint16)
    for ply in range(n_plies):
        raw_move = pv_moves[ply]
        move = chess.Move.from_uci(raw_move) if isinstance(raw_move, str) else raw_move
        if flipped:
            move = mirror_move(move)
        if move not in board.legal_moves:
            raise ValueError(f"illegal PV move {move.uci()} at ply {ply} in {board.fen()}")

        start = ply * BLOCK_LEN
        out[start : start + STATE_LEN] = encode_state(board)
        out[start + MOVE_SLOT] = move_to_id(move)
        board.push(move)

    return out, flipped


def unpack_trajectory(tokens: Sequence[int], n_plies: int = 4) -> tuple[list[chess.Board], list[chess.Move]]:
    """Decode a clean trajectory back into lists of boards and moves.

    Raises ValueError if any state or move slot contains MASK_ID or an out-of-range token.
    """
    boards: list[chess.Board] = []
    moves: list[chess.Move] = []
    for ply in range(n_plies):
        start = ply * BLOCK_LEN
        boards.append(decode_state(tokens[start : start + STATE_LEN]))
        moves.append(id_to_move(int(tokens[start + MOVE_SLOT])))
    return boards, moves


def trajectory_legality_stats(
    seq_ids: Sequence[int],
    root_board: chess.Board,
    n_plies: int = 4,
) -> dict[str, list[bool]]:
    """Check per-ply move legality and exact S_{k+1} transition consistency.

    `root_board` must match the coordinate frame of `seq_ids` (i.e. already
    canonicalized if the model was trained on mirrored positions).
    Returns `move_legal` of length `n_plies` and `state_exact` of length
    `n_plies - 1` (ply 0 root state `S_0` is not checked).
    """
    needed = n_plies * BLOCK_LEN
    if len(seq_ids) < needed:
        raise ValueError(f"expected at least {needed} tokens for {n_plies} plies, got {len(seq_ids)}")
    board = root_board.copy(stack=False)
    move_legal: list[bool] = []
    state_exact: list[bool] = []
    chain_alive = True

    for ply in range(n_plies):
        start = ply * BLOCK_LEN
        # Check whether the imagined state matches the true board before pushing.
        if ply > 0:
            if chain_alive:
                true_state = encode_state(board)
                exact = all(int(seq_ids[start + i]) == true_state[i] for i in range(STATE_LEN))
            else:
                exact = False
            state_exact.append(exact)

        try:
            move = id_to_move(int(seq_ids[start + MOVE_SLOT]))
            legal = chain_alive and (move in board.legal_moves)
        except ValueError:
            move = None
            legal = False

        move_legal.append(legal)
        if legal and move is not None:
            board.push(move)
        else:
            chain_alive = False

    return {"move_legal": move_legal, "state_exact": state_exact}

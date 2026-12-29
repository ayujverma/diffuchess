"""Fixed vocabulary layout for 68-token chess ply blocks.

Each ply in a trajectory occupies exactly BLOCK_LEN = 68 tokens:
    slots  0..63 : board squares a1..h8 (13 classes: empty + 6W + 6B)
    slot      64 : side to move (2 classes: white, black)
    slot      65 : castling rights bitmask (16 classes: K=1, Q=2, k=4, q=8)
    slot      66 : en passant square (65 classes: a1..h8 + none)
    slot      67 : UCI move (all syntactically valid chess moves)

Keeping one flat vocabulary makes embedding lookup and [MASK] corruption
straightforward, while `build_slot_valid_mask()` lets us restrict output logits
so the model can never predict a pawn on a move slot or vice versa.
"""

from __future__ import annotations

import chess
import torch

# Token index ranges in the shared vocabulary.
NUM_PIECE_TOKENS = 13  # 0 = empty, 1..6 = PNBRQK, 7..12 = pnbrqk
NUM_TURN_TOKENS = 2
NUM_CASTLE_TOKENS = 16
NUM_EP_TOKENS = 65  # 0..63 = target square, 64 = no en passant

PIECE_OFFSET = 0
TURN_OFFSET = PIECE_OFFSET + NUM_PIECE_TOKENS       # 13
CASTLE_OFFSET = TURN_OFFSET + NUM_TURN_TOKENS       # 15
EP_OFFSET = CASTLE_OFFSET + NUM_CASTLE_TOKENS       # 31
MOVE_OFFSET = EP_OFFSET + NUM_EP_TOKENS             # 96

# Fixed slot positions inside each ply block.
SQ_START = 0
SQ_END = 64
TURN_SLOT = 64
CASTLE_SLOT = 65
EP_SLOT = 66
MOVE_SLOT = 67
STATE_LEN = 67
BLOCK_LEN = 68

PIECE_ORDER = [
    None,
    chess.Piece(chess.PAWN, chess.WHITE),
    chess.Piece(chess.KNIGHT, chess.WHITE),
    chess.Piece(chess.BISHOP, chess.WHITE),
    chess.Piece(chess.ROOK, chess.WHITE),
    chess.Piece(chess.QUEEN, chess.WHITE),
    chess.Piece(chess.KING, chess.WHITE),
    chess.Piece(chess.PAWN, chess.BLACK),
    chess.Piece(chess.KNIGHT, chess.BLACK),
    chess.Piece(chess.BISHOP, chess.BLACK),
    chess.Piece(chess.ROOK, chess.BLACK),
    chess.Piece(chess.QUEEN, chess.BLACK),
    chess.Piece(chess.KING, chess.BLACK),
]

PIECE_TO_IDX: dict[tuple[int, bool], int] = {
    (p.piece_type, p.color): i for i, p in enumerate(PIECE_ORDER) if p is not None
}


def _build_uci_vocab() -> list[str]:
    """Enumerate every legal-shape UCI move (queen/knight rays + promotions).

    We include promotions for both sides (ranks 7->8 and 2->1) so moves on
    opponent plies inside a multi-ply PV are always encodable after root
    color canonicalization. Castling is already covered by king 2-file slides.
    """
    moves: set[str] = set()
    promos = (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)

    for src in range(64):
        sf, sr = chess.square_file(src), chess.square_rank(src)
        for dst in range(64):
            if src == dst:
                continue
            df, dr = chess.square_file(dst), chess.square_rank(dst)
            adf, adr = abs(df - sf), abs(dr - sr)

            is_queen_move = (sf == df) or (sr == dr) or (adf == adr)
            is_knight_move = (adf, adr) in ((1, 2), (2, 1))
            if not (is_queen_move or is_knight_move):
                continue

            moves.add(chess.Move(src, dst).uci())

            # Pawn promotions only happen one rank forward (straight or diagonal capture).
            if adf <= 1 and ((sr == 6 and dr == 7) or (sr == 1 and dr == 0)):
                for promo in promos:
                    moves.add(chess.Move(src, dst, promotion=promo).uci())

    return sorted(moves)


ID_TO_UCI: tuple[str, ...] = tuple(_build_uci_vocab())
UCI_TO_LOCAL_ID: dict[str, int] = {u: i for i, u in enumerate(ID_TO_UCI)}
NUM_MOVES = len(ID_TO_UCI)

MASK_ID = MOVE_OFFSET + NUM_MOVES
VOCAB_SIZE = MASK_ID + 1


def move_to_id(move: chess.Move | str) -> int:
    """Map a chess.Move or UCI string to its global vocabulary token id."""
    uci = move if isinstance(move, str) else move.uci()
    try:
        return MOVE_OFFSET + UCI_TO_LOCAL_ID[uci]
    except KeyError as exc:
        raise ValueError(f"move {uci!r} is not in the UCI vocabulary") from exc


def id_to_move(token_id: int) -> chess.Move:
    """Map a global move token id back to a chess.Move."""
    local = token_id - MOVE_OFFSET
    if not (0 <= local < NUM_MOVES):
        raise ValueError(f"token id {token_id} is not a move token")
    return chess.Move.from_uci(ID_TO_UCI[local])


def slot_token_range(slot: int) -> tuple[int, int]:
    """Return [lo, hi) valid clean token ids for a slot in [0, BLOCK_LEN)."""
    if 0 <= slot < 64:
        return PIECE_OFFSET, TURN_OFFSET
    if slot == TURN_SLOT:
        return TURN_OFFSET, CASTLE_OFFSET
    if slot == CASTLE_SLOT:
        return CASTLE_OFFSET, EP_OFFSET
    if slot == EP_SLOT:
        return EP_OFFSET, MOVE_OFFSET
    if slot == MOVE_SLOT:
        return MOVE_OFFSET, MASK_ID
    raise ValueError(f"invalid slot index: {slot}")


def build_slot_valid_mask() -> torch.Tensor:
    """Build [BLOCK_LEN, VOCAB_SIZE] bool mask of valid non-MASK predictions per slot."""
    mask = torch.zeros((BLOCK_LEN, VOCAB_SIZE), dtype=torch.bool)
    for slot in range(BLOCK_LEN):
        lo, hi = slot_token_range(slot)
        mask[slot, lo:hi] = True
    return mask

//! Packed ply format (mirrored in `src/chess_time/data/format.py`).
//!
//! One record of [`PLY_BYTES`] bytes describes the position *before* a move:
//!
//! | bytes  | field   | encoding                                                         |
//! |--------|---------|------------------------------------------------------------------|
//! | 0..32  | board   | 4-bit piece code per square a1..h8, low nibble = even square      |
//! | 32..34 | move    | u16 LE: from | to << 6 | promo << 12 (absolute squares)           |
//! | 34..36 | clock   | u16 LE: seconds left for the mover before moving, `CLOCK_UNKNOWN` |
//! | 36..38 | eval    | i16 LE: centipawns from White's view, mates ±(MATE_BASE - n)      |
//! | 38..40 | misc    | u16 LE: stm | castling KQkq << 1 | (ep file + 1) << 5 | rule50 << 9 |
//!
//! Piece codes: 0 empty, 1..=6 white P N B R Q K, 7..=12 black P N B R Q K.
//! Promotion codes: 0 none, 1 knight, 2 bishop, 3 rook, 4 queen.
//! Castling moves are stored as the king's two-square move (e1g1, e1c1, ...).

use shakmaty::{
    Board, CastlingMode, CastlingSide, Chess, Color, EnPassantMode, Move, Piece, Position, Role, Square,
    uci::UciMove,
};

pub const PLY_BYTES: usize = 40;
pub const CLOCK_UNKNOWN: u16 = u16::MAX;
pub const EVAL_NONE: i16 = i16::MIN;
pub const MATE_BASE: i16 = 30000;
pub const EVAL_CP_LIMIT: i32 = 29000;

pub type PlyRecord = [u8; PLY_BYTES];

pub fn piece_code(piece: Piece) -> u8 {
    let role = piece.role as u8;
    match piece.color {
        Color::White => role,
        Color::Black => role + 6,
    }
}

pub fn encode_board(board: &Board) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (sq, piece) in board.iter() {
        let idx = sq.to_usize();
        let code = piece_code(piece);
        out[idx / 2] |= if idx % 2 == 0 { code } else { code << 4 };
    }
    out
}

fn promo_code(role: Option<Role>) -> u16 {
    match role {
        None => 0,
        Some(Role::Knight) => 1,
        Some(Role::Bishop) => 2,
        Some(Role::Rook) => 3,
        Some(Role::Queen) => 4,
        Some(_) => 0,
    }
}

/// Encodes a legal move; castling becomes the king's two-square move.
pub fn encode_move(m: Move) -> u16 {
    match m.to_uci(CastlingMode::Standard) {
        UciMove::Normal { from, to, promotion } => {
            from.to_u32() as u16 | (to.to_u32() as u16) << 6 | promo_code(promotion) << 12
        }
        _ => 0,
    }
}

pub fn encode_misc(pos: &Chess) -> u16 {
    let castles = pos.castles();
    let mut misc = u16::from(pos.turn() == Color::Black);
    let rights = [
        (Color::White, CastlingSide::KingSide),
        (Color::White, CastlingSide::QueenSide),
        (Color::Black, CastlingSide::KingSide),
        (Color::Black, CastlingSide::QueenSide),
    ];
    for (bit, (color, side)) in rights.into_iter().enumerate() {
        if castles.has(color, side) {
            misc |= 1 << (1 + bit);
        }
    }
    if let Some(ep) = pos.ep_square(EnPassantMode::Legal) {
        misc |= (ep.file().to_u32() as u16 + 1) << 5;
    }
    misc |= (pos.halfmoves().min(127) as u16) << 9;
    misc
}

pub fn encode_ply(pos: &Chess, mv: u16, clock: u16, eval: i16) -> PlyRecord {
    let mut rec = [0u8; PLY_BYTES];
    rec[..32].copy_from_slice(&encode_board(pos.board()));
    rec[32..34].copy_from_slice(&mv.to_le_bytes());
    rec[34..36].copy_from_slice(&clock.to_le_bytes());
    rec[36..38].copy_from_slice(&eval.to_le_bytes());
    rec[38..40].copy_from_slice(&encode_misc(pos).to_le_bytes());
    rec
}

/// Decodes the piece code of one square (test helper and debugging aid).
pub fn board_code_at(rec: &PlyRecord, sq: Square) -> u8 {
    let idx = sq.to_usize();
    let byte = rec[idx / 2];
    if idx % 2 == 0 { byte & 0x0f } else { byte >> 4 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::fen::Fen;

    fn pos(fen: &str) -> Chess {
        Fen::from_ascii(fen.as_bytes()).unwrap().into_position(CastlingMode::Standard).unwrap()
    }

    #[test]
    fn start_position_board_and_misc() {
        let rec = encode_ply(&Chess::default(), 0, CLOCK_UNKNOWN, EVAL_NONE);
        assert_eq!(board_code_at(&rec, Square::E1), 6); // white king
        assert_eq!(board_code_at(&rec, Square::D8), 11); // black queen
        assert_eq!(board_code_at(&rec, Square::E4), 0);
        let misc = u16::from_le_bytes([rec[38], rec[39]]);
        assert_eq!(misc & 1, 0); // white to move
        assert_eq!((misc >> 1) & 0xf, 0xf); // KQkq
        assert_eq!((misc >> 5) & 0xf, 0); // no ep
        assert_eq!(misc >> 9, 0); // rule50
    }

    #[test]
    fn ep_only_when_legal() {
        // d5 pawn can capture e5xd6? Here black just played e7e5 next to a white pawn on d5.
        let with_capture = pos("rnbqkbnr/pppp1ppp/8/3Pp3/8/8/PPP1PPPP/RNBQKBNR w KQkq e6 0 3");
        assert_eq!((encode_misc(&with_capture) >> 5) & 0xf, 5); // e-file + 1
        let without = pos("rnbqkbnr/pppp1ppp/8/4p3/8/8/PPPPPPPP/RNBQKBNR w KQkq e6 0 2");
        assert_eq!((encode_misc(&without) >> 5) & 0xf, 0);
    }

    #[test]
    fn castling_is_king_two_squares() {
        let p = pos("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1");
        let castle = p
            .legal_moves()
            .into_iter()
            .find(|m| m.castling_side() == Some(CastlingSide::KingSide))
            .unwrap();
        let mv = encode_move(castle);
        assert_eq!(mv & 63, Square::E1.to_u32() as u16);
        assert_eq!((mv >> 6) & 63, Square::G1.to_u32() as u16);
    }

    #[test]
    fn promotion_codes() {
        let p = pos("8/P6k/8/8/8/8/8/K7 w - - 0 1");
        let mut promos: Vec<u16> =
            p.legal_moves().into_iter().filter(|m| m.is_promotion()).map(|m| encode_move(m) >> 12).collect();
        promos.sort();
        assert_eq!(promos, vec![1, 2, 3, 4]);
    }
}

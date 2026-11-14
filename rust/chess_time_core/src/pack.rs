//! Lichess movetext → packed plies.
//!
//! Movetext is the PGN body without headers, e.g.
//! `1. e4 { [%eval 0.2] [%clk 0:03:00] } 1... e5 { [%clk 0:03:00] } 1-0`.
//! Comments after a move carry that move's clock (time left *after* the move)
//! and the engine evaluation of the position *after* the move.

use rayon::prelude::*;
use shakmaty::{Chess, Position, san::SanPlus};

use crate::format::{
    CLOCK_UNKNOWN, EVAL_CP_LIMIT, EVAL_NONE, MATE_BASE, PLY_BYTES, PlyRecord, encode_move, encode_ply,
};

#[derive(Debug, PartialEq, Eq)]
pub enum PackError {
    BadSan(String),
    IllegalSan(String),
}

/// Parses `H:MM:SS` (optionally with fractional seconds) into whole seconds.
pub fn parse_clock(s: &str) -> Option<u32> {
    let mut parts = s.trim().split(':');
    let h: u32 = parts.next()?.parse().ok()?;
    let m: u32 = parts.next()?.parse().ok()?;
    let sec: f32 = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some(h * 3600 + m * 60 + sec as u32)
}

/// Parses `0.17` (pawns) or `#-3` (mate) from White's point of view.
pub fn parse_eval(s: &str) -> Option<i16> {
    let s = s.trim();
    if let Some(mate) = s.strip_prefix('#') {
        let n: i32 = mate.parse().ok()?;
        let dist = n.unsigned_abs().min(MATE_BASE as u32 - 1) as i16;
        return Some(if n >= 0 { MATE_BASE - dist } else { -(MATE_BASE - dist) });
    }
    let pawns: f32 = s.parse().ok()?;
    let cp = (pawns * 100.0).round() as i32;
    Some(cp.clamp(-EVAL_CP_LIMIT, EVAL_CP_LIMIT) as i16)
}

fn command_arg<'a>(comment: &'a str, command: &str) -> Option<&'a str> {
    let start = comment.find(command)? + command.len();
    let rest = &comment[start..];
    Some(&rest[..rest.find(']')?])
}

fn is_result(token: &str) -> bool {
    matches!(token, "1-0" | "0-1" | "1/2-1/2" | "*")
}

/// Strips a leading move number such as `12.` or `12...` (also `12.e4`).
fn strip_move_number(token: &str) -> &str {
    let digits = token.bytes().take_while(u8::is_ascii_digit).count();
    if digits > 0 && token.as_bytes().get(digits) == Some(&b'.') {
        token[digits..].trim_start_matches('.')
    } else {
        token
    }
}

pub fn pack_movetext(text: &str) -> Result<Vec<PlyRecord>, PackError> {
    let bytes = text.as_bytes();
    let mut pos = Chess::default();
    let mut recs: Vec<PlyRecord> = Vec::with_capacity(128);
    let mut clk_after: Vec<Option<u32>> = Vec::with_capacity(128);
    let mut eval_after: Vec<Option<i16>> = Vec::with_capacity(128);

    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b' ' | b'\n' | b'\r' | b'\t' => i += 1,
            b'{' => {
                let end = text[i + 1..].find('}').map_or(bytes.len(), |e| i + 1 + e);
                let comment = &text[i + 1..end];
                if let Some(last) = recs.len().checked_sub(1) {
                    if let Some(c) = command_arg(comment, "[%clk ").and_then(parse_clock) {
                        clk_after[last] = Some(c);
                    }
                    if let Some(e) = command_arg(comment, "[%eval ").and_then(parse_eval) {
                        eval_after[last] = Some(e);
                    }
                }
                i = end + 1;
            }
            b';' => i = text[i..].find('\n').map_or(bytes.len(), |e| i + e + 1),
            b'(' => {
                // Variations do not occur in Lichess dumps; skip them (and their comments).
                let mut depth = 0usize;
                let mut in_comment = false;
                while i < bytes.len() {
                    match (bytes[i], in_comment) {
                        (b'{', false) => in_comment = true,
                        (b'}', true) => in_comment = false,
                        (b'(', false) => depth += 1,
                        (b')', false) => {
                            depth -= 1;
                            if depth == 0 {
                                i += 1;
                                break;
                            }
                        }
                        _ => {}
                    }
                    i += 1;
                }
            }
            b'$' => {
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            _ => {
                let start = i;
                while i < bytes.len() && !matches!(bytes[i], b' ' | b'\n' | b'\r' | b'\t' | b'{' | b'(' | b';') {
                    i += 1;
                }
                let token = &text[start..i];
                if is_result(token) {
                    break;
                }
                let token = strip_move_number(token).trim_end_matches(['!', '?']);
                if token.is_empty() {
                    continue;
                }
                let san = SanPlus::from_ascii(token.as_bytes()).map_err(|_| PackError::BadSan(token.into()))?;
                let m = san.san.to_move(&pos).map_err(|_| PackError::IllegalSan(token.into()))?;
                recs.push(encode_ply(&pos, encode_move(m), CLOCK_UNKNOWN, EVAL_NONE));
                clk_after.push(None);
                eval_after.push(None);
                pos.play_unchecked(m);
            }
        }
    }

    // The mover's clock before ply k is their clock after ply k-2; the
    // evaluation of the position before ply k is the one given after ply k-1.
    for k in 0..recs.len() {
        let clock = k
            .checked_sub(2)
            .and_then(|j| clk_after[j])
            .map_or(CLOCK_UNKNOWN, |c| c.min(u32::from(CLOCK_UNKNOWN) - 1) as u16);
        let eval = k.checked_sub(1).and_then(|j| eval_after[j]).unwrap_or(EVAL_NONE);
        recs[k][34..36].copy_from_slice(&clock.to_le_bytes());
        recs[k][36..38].copy_from_slice(&eval.to_le_bytes());
    }
    Ok(recs)
}

/// Packs many games in parallel.
///
/// Returns the flat ply bytes, ply offsets per game (length `n_games + 1`) and
/// a per-game success flag; failed games contribute zero plies.
pub fn pack_many(texts: &[String], threads: usize) -> (Vec<u8>, Vec<u64>, Vec<bool>) {
    let run = || texts.par_iter().map(|t| pack_movetext(t).ok()).collect::<Vec<_>>();
    let results = if threads > 0 {
        rayon::ThreadPoolBuilder::new().num_threads(threads).build().expect("thread pool").install(run)
    } else {
        run()
    };
    let total: usize = results.iter().map(|r| r.as_ref().map_or(0, Vec::len)).sum();
    let mut flat = Vec::with_capacity(total * PLY_BYTES);
    let mut offsets = Vec::with_capacity(results.len() + 1);
    let mut ok = Vec::with_capacity(results.len());
    offsets.push(0u64);
    for r in &results {
        if let Some(plies) = r {
            for p in plies {
                flat.extend_from_slice(p);
            }
        }
        ok.push(r.is_some());
        offsets.push((flat.len() / PLY_BYTES) as u64);
    }
    (flat, offsets, ok)
}

#[cfg(test)]
mod tests {
    use super::*;
    use shakmaty::Square;

    fn field_u16(rec: &PlyRecord, at: usize) -> u16 {
        u16::from_le_bytes([rec[at], rec[at + 1]])
    }

    fn from_to(rec: &PlyRecord) -> (u32, u32, u16) {
        let mv = field_u16(rec, 32);
        (u32::from(mv & 63), u32::from((mv >> 6) & 63), mv >> 12)
    }

    #[test]
    fn clocks_and_evals_shift_to_the_right_ply() {
        let text = "1. e4 { [%clk 0:03:00] } 1... e5 { [%clk 0:02:59] } \
                    2. Nf3 { [%eval 0.25] [%clk 0:02:58] } 2... Nc6 { [%eval #-3] [%clk 0:02:57] } 1-0";
        let recs = pack_movetext(text).unwrap();
        assert_eq!(recs.len(), 4);
        let clocks: Vec<u16> = recs.iter().map(|r| field_u16(r, 34)).collect();
        assert_eq!(clocks, vec![CLOCK_UNKNOWN, CLOCK_UNKNOWN, 180, 179]);
        let evals: Vec<i16> = recs.iter().map(|r| field_u16(r, 36) as i16).collect();
        assert_eq!(evals, vec![EVAL_NONE, EVAL_NONE, EVAL_NONE, 25]);
    }

    #[test]
    fn castling_en_passant_promotion_and_annotations() {
        let text = "1.e4 d5 2. e5 f5 3. exf6 Nc6 4. fxg7 Nf6 5. gxh8=N Be6 6. Nf3 Qd7?! \
                    7. Bc4 O-O-O 8. O-O $1 h6 1/2-1/2";
        let recs = pack_movetext(text).unwrap();
        assert_eq!(recs.len(), 16);
        assert_eq!(from_to(&recs[4]), (Square::E5.to_u32(), Square::F6.to_u32(), 0));
        assert_eq!((field_u16(&recs[4], 38) >> 5) & 0xf, 6); // ep on the f-file is legal
        assert_eq!(from_to(&recs[8]), (Square::G7.to_u32(), Square::H8.to_u32(), 1)); // =N
        assert_eq!(from_to(&recs[13]), (Square::E8.to_u32(), Square::C8.to_u32(), 0));
        assert_eq!(from_to(&recs[14]), (Square::E1.to_u32(), Square::G1.to_u32(), 0));
    }

    #[test]
    fn illegal_moves_fail_the_game() {
        assert_eq!(pack_movetext("1. e4 e4 1-0"), Err(PackError::IllegalSan("e4".into())));
        let (flat, offsets, ok) = pack_many(&["1. e4 1-0".into(), "1. Ke3 0-1".into()], 1);
        assert_eq!(flat.len(), PLY_BYTES);
        assert_eq!(offsets, vec![0, 1, 1]);
        assert_eq!(ok, vec![true, false]);
    }

    #[test]
    fn parse_helpers() {
        assert_eq!(parse_clock("0:03:00"), Some(180));
        assert_eq!(parse_clock("1:00:05.5"), Some(3605));
        assert_eq!(parse_eval("-1.5"), Some(-150));
        assert_eq!(parse_eval("#3"), Some(MATE_BASE - 3));
        assert_eq!(parse_eval("#-1"), Some(-(MATE_BASE - 1)));
        assert_eq!(parse_eval("400"), Some(EVAL_CP_LIMIT as i16));
    }
}

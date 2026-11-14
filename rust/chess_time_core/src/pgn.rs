//! Streaming reader for Lichess PGN dumps with header filtering.
//!
//! Lichess dumps are `[Key "Value"]` header lines, a blank line, the movetext
//! on one line, and a blank line. Only games that pass [`HeaderFilter`] keep
//! their movetext; everything else is counted and skipped.

use std::collections::HashSet;
use std::io::{self, BufRead};

/// Header fields of a kept game.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GameHeader {
    pub white_elo: u16,
    pub black_elo: u16,
    /// 1 white win, 0 draw, -1 black win.
    pub result: i8,
    /// Index into [`HeaderFilter::terminations`].
    pub termination: u8,
    pub tc_base: u16,
    pub tc_inc: u8,
    /// UTC date as yyyymm.
    pub month: u32,
}

#[derive(Debug, Clone)]
pub struct HeaderFilter {
    pub event_prefixes: Vec<String>,
    pub time_controls: HashSet<String>,
    pub terminations: Vec<String>,
    pub skip_bots: bool,
}

#[derive(Default)]
struct RawGame {
    event: String,
    result: String,
    termination: String,
    time_control: String,
    white_elo: String,
    black_elo: String,
    white_title: String,
    black_title: String,
    utc_date: String,
    variant: String,
}

impl RawGame {
    fn set(&mut self, key: &str, value: &str) {
        let slot = match key {
            "Event" => &mut self.event,
            "Result" => &mut self.result,
            "Termination" => &mut self.termination,
            "TimeControl" => &mut self.time_control,
            "WhiteElo" => &mut self.white_elo,
            "BlackElo" => &mut self.black_elo,
            "WhiteTitle" => &mut self.white_title,
            "BlackTitle" => &mut self.black_title,
            "UTCDate" => &mut self.utc_date,
            "Variant" => &mut self.variant,
            _ => return,
        };
        slot.clear();
        slot.push_str(value);
    }
}

impl HeaderFilter {
    fn accept(&self, g: &RawGame) -> Option<GameHeader> {
        if !self.event_prefixes.iter().any(|p| g.event.starts_with(p.as_str())) {
            return None;
        }
        if !(g.variant.is_empty() || g.variant == "Standard") || !self.time_controls.contains(&g.time_control) {
            return None;
        }
        if self.skip_bots && (g.white_title == "BOT" || g.black_title == "BOT") {
            return None;
        }
        let termination = self.terminations.iter().position(|t| *t == g.termination)? as u8;
        let result = match g.result.as_str() {
            "1-0" => 1,
            "0-1" => -1,
            "1/2-1/2" => 0,
            _ => return None,
        };
        let (base, inc) = g.time_control.split_once('+')?;
        let mut date = g.utc_date.split('.');
        let year: u32 = date.next()?.parse().ok()?;
        let month: u32 = date.next()?.parse().ok()?;
        Some(GameHeader {
            white_elo: g.white_elo.parse().ok()?,
            black_elo: g.black_elo.parse().ok()?,
            result,
            termination,
            tc_base: base.parse().ok()?,
            tc_inc: inc.parse().ok()?,
            month: year * 100 + month,
        })
    }
}

fn parse_header_line(line: &str) -> Option<(&str, &str)> {
    let inner = line.trim_end().strip_prefix('[')?.strip_suffix(']')?;
    let (key, rest) = inner.split_once(' ')?;
    let value = rest.trim().strip_prefix('"')?.strip_suffix('"')?;
    Some((key, value))
}

pub struct PgnReader<R: BufRead> {
    input: R,
    line: String,
    /// Header line already read for the next game.
    pending_header: bool,
    pub games_seen: u64,
}

impl<R: BufRead> PgnReader<R> {
    pub fn new(input: R) -> Self {
        Self { input, line: String::new(), pending_header: false, games_seen: 0 }
    }

    fn read_line(&mut self) -> io::Result<bool> {
        self.line.clear();
        Ok(self.input.read_line(&mut self.line)? > 0)
    }

    /// Reads one game. Returns `None` at end of input; the movetext is only
    /// collected when `keep` accepts the headers.
    fn next_game(
        &mut self,
        mut keep: impl FnMut(&RawGame) -> bool,
    ) -> io::Result<Option<(RawGame, Option<String>)>> {
        let mut raw = RawGame::default();
        let mut saw_header = false;
        // Headers.
        loop {
            if !self.pending_header && !self.read_line()? {
                return Ok(None);
            }
            self.pending_header = false;
            if self.line.starts_with('[') {
                saw_header = true;
                if let Some((k, v)) = parse_header_line(&self.line) {
                    raw.set(k, v);
                }
            } else if self.line.trim().is_empty() {
                if saw_header {
                    break;
                }
            } else {
                break; // movetext without a blank separator line
            }
        }
        let wanted = keep(&raw);
        let mut movetext = String::new();
        // Movetext: everything up to the next header line or end of input.
        if !self.line.starts_with('[') && !self.line.trim().is_empty() && wanted {
            movetext.push_str(self.line.trim_end());
        }
        loop {
            if !self.read_line()? {
                break;
            }
            if self.line.starts_with('[') {
                self.pending_header = true;
                break;
            }
            if wanted && !self.line.trim().is_empty() {
                if !movetext.is_empty() {
                    movetext.push(' ');
                }
                movetext.push_str(self.line.trim_end());
            }
        }
        self.games_seen += 1;
        Ok(Some((raw, wanted.then_some(movetext))))
    }

    /// Skips `n` games without filtering (used to resume a month).
    pub fn skip(&mut self, n: u64) -> io::Result<u64> {
        let mut skipped = 0;
        while skipped < n && self.next_game(|_| false)?.is_some() {
            skipped += 1;
        }
        Ok(skipped)
    }

    /// Reads up to `max_games` source games and returns the ones that pass the filter.
    pub fn next_batch(
        &mut self,
        filter: &HeaderFilter,
        max_games: u64,
    ) -> io::Result<(Vec<GameHeader>, Vec<String>, u64)> {
        let mut headers = Vec::new();
        let mut movetexts = Vec::new();
        let mut read = 0;
        while read < max_games {
            let mut accepted = None;
            let Some((_, movetext)) = self.next_game(|raw| {
                accepted = filter.accept(raw);
                accepted.is_some()
            })?
            else {
                break;
            };
            read += 1;
            if let (Some(h), Some(m)) = (accepted, movetext) {
                headers.push(h);
                movetexts.push(m);
            }
        }
        Ok((headers, movetexts, read))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    const PGN: &str = r#"[Event "Rated Blitz game"]
[Site "https://lichess.org/game/a"]
[Result "1-0"]
[UTCDate "2026.10.01"]
[WhiteElo "1825"]
[BlackElo "1790"]
[TimeControl "180+2"]
[Termination "Normal"]

1. e4 { [%clk 0:03:00] } 1... e5 { [%clk 0:03:00] } 2. Qh5 1-0

[Event "Rated Bullet game"]
[Result "0-1"]
[UTCDate "2026.10.01"]
[WhiteElo "1500"]
[BlackElo "1500"]
[TimeControl "60+0"]
[Termination "Normal"]

1. d4 0-1

[Event "Rated Blitz game"]
[Result "1/2-1/2"]
[UTCDate "2026.10.02"]
[WhiteElo "2410"]
[BlackElo "2390"]
[WhiteTitle "BOT"]
[TimeControl "180+0"]
[Termination "Normal"]

1. c4 1/2-1/2

[Event "Rated Blitz game"]
[Result "0-1"]
[UTCDate "2026.10.03"]
[WhiteElo "1200"]
[BlackElo "1210"]
[TimeControl "180+0"]
[Termination "Time forfeit"]

1. f3 e5 2. g4 Qh4# 0-1
"#;

    fn filter() -> HeaderFilter {
        HeaderFilter {
            event_prefixes: vec!["Rated Blitz".into()],
            time_controls: ["180+0", "180+2"].iter().map(|s| s.to_string()).collect(),
            terminations: vec!["Normal".into(), "Time forfeit".into()],
            skip_bots: true,
        }
    }

    #[test]
    fn filters_headers_and_keeps_movetext() {
        let mut r = PgnReader::new(Cursor::new(PGN));
        let (headers, movetexts, read) = r.next_batch(&filter(), 100).unwrap();
        assert_eq!(read, 4);
        assert_eq!(headers.len(), 2);
        assert_eq!(
            headers[0],
            GameHeader {
                white_elo: 1825,
                black_elo: 1790,
                result: 1,
                termination: 0,
                tc_base: 180,
                tc_inc: 2,
                month: 202610
            }
        );
        assert_eq!(headers[1].termination, 1);
        assert_eq!(headers[1].result, -1);
        assert!(movetexts[0].starts_with("1. e4 { [%clk 0:03:00] }"));
        assert_eq!(movetexts[1], "1. f3 e5 2. g4 Qh4# 0-1");
    }

    #[test]
    fn batches_and_skip_count_source_games() {
        let mut r = PgnReader::new(Cursor::new(PGN));
        assert_eq!(r.skip(1).unwrap(), 1);
        let (headers, _, read) = r.next_batch(&filter(), 2).unwrap();
        assert_eq!((headers.len(), read), (0, 2));
        let (headers, _, read) = r.next_batch(&filter(), 10).unwrap();
        assert_eq!((headers.len(), read), (1, 1));
        assert_eq!(r.games_seen, 4);
        assert_eq!(r.next_batch(&filter(), 10).unwrap().2, 0);
    }
}

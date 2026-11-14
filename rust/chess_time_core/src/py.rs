use std::fs::File;
use std::io::{BufRead, BufReader};

use numpy::{IntoPyArray, PyArray1, PyArray2, PyArray3, PyReadonlyArray1, ndarray::Array2, ndarray::Array3};
use pyo3::{
    exceptions::{PyIOError, PyValueError},
    prelude::*,
    types::{PyBytes, PyDict},
};
use shakmaty::{CastlingMode, Chess, Move, Position, fen::Fen};

use crate::format::{CLOCK_UNKNOWN, EVAL_NONE, PLY_BYTES, encode_ply};
use crate::mcts::{HISTORY, SearchConfig, Tree, parse_uci};
use crate::pack::pack_many;
use crate::pgn::{HeaderFilter, PgnReader};

/// Streams a (optionally zstd-compressed) Lichess PGN file and filters games by header.
#[pyclass(unsendable)]
struct PgnBatchReader {
    reader: PgnReader<Box<dyn BufRead + Send>>,
    filter: HeaderFilter,
}

#[pymethods]
impl PgnBatchReader {
    #[new]
    #[pyo3(signature = (path, event_prefixes, time_controls, terminations, skip_bots = true, zstd = None))]
    fn new(
        path: &str,
        event_prefixes: Vec<String>,
        time_controls: Vec<String>,
        terminations: Vec<String>,
        skip_bots: bool,
        zstd: Option<bool>,
    ) -> PyResult<Self> {
        let file = File::open(path).map_err(|e| PyIOError::new_err(format!("{path}: {e}")))?;
        let input: Box<dyn BufRead + Send> = if zstd.unwrap_or(path.ends_with(".zst")) {
            let decoder = zstd::Decoder::new(file).map_err(|e| PyIOError::new_err(e.to_string()))?;
            Box::new(BufReader::with_capacity(1 << 20, decoder))
        } else {
            Box::new(BufReader::with_capacity(1 << 20, file))
        };
        let filter = HeaderFilter {
            event_prefixes,
            time_controls: time_controls.into_iter().collect(),
            terminations,
            skip_bots,
        };
        Ok(Self { reader: PgnReader::new(input), filter })
    }

    /// Number of source games read so far (kept or not).
    #[getter]
    fn games_seen(&self) -> u64 {
        self.reader.games_seen
    }

    /// Skips `n` source games; returns how many were actually skipped.
    fn skip(&mut self, py: Python<'_>, n: u64) -> PyResult<u64> {
        let reader = &mut self.reader;
        py.detach(move || reader.skip(n)).map_err(|e| PyIOError::new_err(e.to_string()))
    }

    /// Reads up to `max_games` source games.
    ///
    /// Returns `(headers: dict[str, ndarray], movetexts: list[str], games_read: int)`
    /// for the games that pass the header filter.
    fn next_batch<'py>(
        &mut self,
        py: Python<'py>,
        max_games: u64,
    ) -> PyResult<(Bound<'py, PyDict>, Vec<String>, u64)> {
        let (reader, filter) = (&mut self.reader, &self.filter);
        let (headers, movetexts, read) = py
            .detach(move || reader.next_batch(filter, max_games))
            .map_err(|e| PyIOError::new_err(e.to_string()))?;
        let dict = PyDict::new(py);
        macro_rules! column {
            ($name:literal, $field:ident) => {
                dict.set_item($name, headers.iter().map(|h| h.$field).collect::<Vec<_>>().into_pyarray(py))?
            };
        }
        column!("white_elo", white_elo);
        column!("black_elo", black_elo);
        column!("result", result);
        column!("termination", termination);
        column!("tc_base", tc_base);
        column!("tc_inc", tc_inc);
        column!("month", month);
        Ok((dict, movetexts, read))
    }
}

fn uci(m: Move) -> String {
    m.to_uci(CastlingMode::Standard).to_string()
}

fn position(fen: &str) -> PyResult<Chess> {
    Fen::from_ascii(fen.as_bytes())
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .into_position(CastlingMode::Standard)
        .map_err(|e| PyValueError::new_err(e.to_string()))
}

/// PUCT search tree with batched leaf evaluation (see `mcts.rs`).
///
/// Loop: `select(B)` → evaluate the returned positions → `expand(logits, values, draws)`.
/// Sendable: the UCI engine searches each `go` in a new thread while keeping the tree.
#[pyclass]
struct Mcts {
    tree: Tree,
}

#[pymethods]
impl Mcts {
    /// A tree for the position after `moves` (UCI) from `fen`.
    #[new]
    #[pyo3(signature = (fen, moves, cpuct = 1.75, fpu_reduction = 0.33, policy_temperature = 1.0))]
    fn new(fen: &str, moves: Vec<String>, cpuct: f32, fpu_reduction: f32, policy_temperature: f32) -> PyResult<Self> {
        let start = position(fen)?;
        let mut pos = start.clone();
        let mut played = Vec::with_capacity(moves.len());
        for text in &moves {
            let m = parse_uci(&pos, text).map_err(PyValueError::new_err)?;
            pos.play_unchecked(m);
            played.push(m);
        }
        let cfg = SearchConfig { cpuct, fpu_reduction, policy_temperature };
        Ok(Self { tree: Tree::new(start, &played, cfg).map_err(PyValueError::new_err)? })
    }

    /// Completed playouts (root visits).
    #[getter]
    fn visits(&self) -> u32 {
        self.tree.visits()
    }

    /// Collects up to `max_leaves` positions for the network.
    ///
    /// Returns `(plies uint8[B, 8, 40], hist_len int64[B], actions int64[M], offsets int64[B + 1])`;
    /// leaf b's legal moves are `actions[offsets[b]:offsets[b + 1]]` (policy indices).
    #[allow(clippy::type_complexity)]
    fn select<'py>(
        &mut self,
        py: Python<'py>,
        max_leaves: usize,
    ) -> PyResult<(
        Bound<'py, PyArray3<u8>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i64>>,
        Bound<'py, PyArray1<i64>>,
    )> {
        if self.tree.n_pending() > 0 {
            return Err(PyValueError::new_err("select: expand the previous batch first"));
        }
        let n = self.tree.select(max_leaves);
        let leaves = self.tree.pending();
        let mut flat = Vec::with_capacity(n * HISTORY * PLY_BYTES);
        let (mut hist_len, mut actions, mut offsets) = (Vec::with_capacity(n), Vec::new(), vec![0i64]);
        for leaf in leaves {
            for rec in &leaf.history {
                flat.extend_from_slice(rec);
            }
            hist_len.push(leaf.hist_len as i64);
            actions.extend(leaf.actions.iter().map(|&a| a as i64));
            offsets.push(actions.len() as i64);
        }
        let plies = Array3::from_shape_vec((n, HISTORY, PLY_BYTES), flat).expect("whole records");
        Ok((plies.into_pyarray(py), hist_len.into_pyarray(py), actions.into_pyarray(py), offsets.into_pyarray(py)))
    }

    /// Network outputs for the last `select`: logits of each leaf's legal moves (concatenated,
    /// float32), and per leaf the value (W - L) and draw probability for its side to move.
    fn expand(
        &mut self,
        logits: PyReadonlyArray1<'_, f32>,
        values: PyReadonlyArray1<'_, f32>,
        draws: PyReadonlyArray1<'_, f32>,
    ) -> PyResult<()> {
        self.tree.expand(logits.as_slice()?, values.as_slice()?, draws.as_slice()?).map_err(PyValueError::new_err)
    }

    /// Re-roots the tree after a move (UCI); returns whether a searched subtree was kept.
    fn advance(&mut self, mv: &str) -> PyResult<bool> {
        let m = parse_uci(self.tree.root_position(), mv).map_err(PyValueError::new_err)?;
        self.tree.advance(m).map_err(PyValueError::new_err)
    }

    /// Root value for the side to move (W - L) and draw probability.
    fn root_value(&self) -> (f32, f32) {
        self.tree.root_value()
    }

    fn best_move(&self) -> Option<String> {
        self.tree.best_move().map(uci)
    }

    #[pyo3(signature = (max_len = 12))]
    fn pv(&self, max_len: usize) -> Vec<String> {
        self.tree.pv(max_len).into_iter().map(uci).collect()
    }

    /// `[(move, visits, q, prior)]` for the root's moves; q is from the root mover's view.
    fn root_stats(&self) -> Vec<(String, u32, f32, f32)> {
        self.tree.root_stats().into_iter().map(|s| (uci(s.mv), s.visits, s.q, s.prior)).collect()
    }
}

#[pyfunction]
fn version() -> &'static str {
    crate::VERSION
}

/// Packs Lichess movetexts into ply records.
///
/// Returns `(plies uint8[N, 40], offsets uint64[G + 1], ok bool[G])`.
#[pyfunction]
#[pyo3(signature = (movetexts, threads = 0))]
#[allow(clippy::type_complexity)]
fn pack_movetexts<'py>(
    py: Python<'py>,
    movetexts: Vec<String>,
    threads: usize,
) -> PyResult<(Bound<'py, PyArray2<u8>>, Bound<'py, PyArray1<u64>>, Bound<'py, PyArray1<bool>>)> {
    let (flat, offsets, ok) = py.detach(move || pack_many(&movetexts, threads));
    let n = flat.len() / PLY_BYTES;
    let plies = Array2::from_shape_vec((n, PLY_BYTES), flat).expect("ply buffer is a whole number of records");
    Ok((plies.into_pyarray(py), offsets.into_pyarray(py), ok.into_pyarray(py)))
}

/// Encodes a FEN as one ply record without a move (test helper).
#[pyfunction]
fn encode_fen<'py>(py: Python<'py>, fen: &str) -> PyResult<Bound<'py, PyBytes>> {
    let pos = position(fen)?;
    Ok(PyBytes::new(py, &encode_ply(&pos, 0, CLOCK_UNKNOWN, EVAL_NONE)))
}

#[pymodule]
fn chess_time_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(pack_movetexts, m)?)?;
    m.add_function(wrap_pyfunction!(encode_fen, m)?)?;
    m.add_class::<PgnBatchReader>()?;
    m.add_class::<Mcts>()?;
    Ok(())
}

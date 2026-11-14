use std::fs::File;
use std::io::{BufRead, BufReader};

use numpy::{IntoPyArray, PyArray1, PyArray2, ndarray::Array2};
use pyo3::{
    exceptions::{PyIOError, PyValueError},
    prelude::*,
    types::{PyBytes, PyDict},
};
use shakmaty::{CastlingMode, Chess, fen::Fen};

use crate::format::{CLOCK_UNKNOWN, EVAL_NONE, PLY_BYTES, encode_ply};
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
    let pos: Chess = Fen::from_ascii(fen.as_bytes())
        .map_err(|e| PyValueError::new_err(e.to_string()))?
        .into_position(CastlingMode::Standard)
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(PyBytes::new(py, &encode_ply(&pos, 0, CLOCK_UNKNOWN, EVAL_NONE)))
}

#[pymodule]
fn chess_time_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    m.add_function(wrap_pyfunction!(pack_movetexts, m)?)?;
    m.add_function(wrap_pyfunction!(encode_fen, m)?)?;
    m.add_class::<PgnBatchReader>()?;
    Ok(())
}

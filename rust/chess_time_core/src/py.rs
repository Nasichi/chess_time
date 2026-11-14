use pyo3::prelude::*;

#[pyfunction]
fn version() -> &'static str {
    crate::VERSION
}

#[pymodule]
fn chess_time_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(version, m)?)?;
    Ok(())
}

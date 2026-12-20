//! One thread limit for all parallel work, set like `POLARS_MAX_THREADS`.
use pyo3::{exceptions::PyValueError, prelude::*};

/// Sizes rayon's global pool from `BINSEQ_MAX_THREADS`, read once at import.
pub fn init() -> PyResult<()> {
    let Ok(value) = std::env::var("BINSEQ_MAX_THREADS") else {
        return Ok(());
    };
    let threads = value
        .trim()
        .parse::<usize>()
        .ok()
        .filter(|&n| n > 0)
        .ok_or_else(|| {
            PyValueError::new_err(format!(
                "BINSEQ_MAX_THREADS must be a positive integer, got {value:?}"
            ))
        })?;
    // Fails only if the pool already started; it keeps its size.
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global();
    Ok(())
}

/// Number of threads binseq uses for parallel work.
#[pyfunction]
pub fn thread_pool_size() -> usize {
    rayon::current_num_threads()
}

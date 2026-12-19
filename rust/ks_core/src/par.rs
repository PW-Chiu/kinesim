//! Thread budget of this process.  A sweep worker is one of many processes; it uses more threads only
//! when the others are idle (the end of a run, one long sweep left).  Every parallel loop keeps the output
//! order of the sequential one, so the answers never depend on the thread count.
use pyo3::prelude::*;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

static WANT: AtomicUsize = AtomicUsize::new(1);
static POOL: OnceLock<Mutex<Option<(usize, std::sync::Arc<rayon::ThreadPool>)>>> = OnceLock::new();

pub fn threads() -> usize {
    WANT.load(Ordering::Relaxed)
}

/// run f on the current thread budget (directly when it is one thread)
pub fn run<R: Send, F: FnOnce() -> R + Send>(f: F) -> R {
    let n = threads();
    if n <= 1 {
        return f();
    }
    let cell = POOL.get_or_init(|| Mutex::new(None));
    let pool = {
        let mut g = cell.lock().unwrap();
        match &*g {
            Some((k, p)) if *k == n => p.clone(),
            _ => {
                let p = std::sync::Arc::new(rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap());
                *g = Some((n, p.clone()));
                p
            }
        }
    };
    pool.install(f)
}

/// work big enough to be worth splitting
pub fn worth(n: usize) -> bool {
    threads() > 1 && n >= 20_000
}

#[pyfunction]
fn set_threads(n: usize) {
    WANT.store(n.clamp(1, 256), Ordering::Relaxed);
}

#[pyfunction]
fn get_threads() -> usize {
    threads()
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(set_threads, m)?)?;
    m.add_function(wrap_pyfunction!(get_threads, m)?)?;
    Ok(())
}

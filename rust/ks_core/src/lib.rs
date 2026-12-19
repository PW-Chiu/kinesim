//! KineSim native core: the inner loops of the interference sweeps, written to give the same answers
//! as the NumPy code they replace (same formulas, same order of floating-point operations).
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray3};
use pyo3::prelude::*;

mod geom;
mod grid;
mod par;
mod route;
mod dynf;
mod cams;
mod xform;

type V3 = [f64; 3];

/// triangles of an (n, 3, 3) float64 array as a flat slice (copied only when not contiguous)
fn tris<'a>(a: &'a PyReadonlyArray3<'a, f64>, buf: &'a mut Vec<f64>) -> &'a [f64] {
    match a.as_slice() {
        Ok(s) => s,
        Err(_) => {
            *buf = a.as_array().iter().cloned().collect();
            &buf[..]
        }
    }
}

fn idx_vec(a: &PyReadonlyArray1<i64>) -> Vec<i64> {
    match a.as_slice() {
        Ok(s) => s.to_vec(),
        Err(_) => a.as_array().iter().cloned().collect(),
    }
}

#[inline]
fn tri_at(t: &[f64], k: usize) -> [V3; 3] {
    let o = 9 * k;
    [
        [t[o], t[o + 1], t[o + 2]],
        [t[o + 3], t[o + 4], t[o + 5]],
        [t[o + 6], t[o + 7], t[o + 8]],
    ]
}

/// kinesim.tri_tri(A[a], B[b]) without making the two gathered copies
#[pyfunction]
fn tri_tri_idx<'py>(
    py: Python<'py>,
    a_t: PyReadonlyArray3<'py, f64>,
    b_t: PyReadonlyArray3<'py, f64>,
    a: PyReadonlyArray1<'py, i64>,
    b: PyReadonlyArray1<'py, i64>,
) -> Bound<'py, PyArray1<bool>> {
    let (mut ba, mut bb) = (Vec::new(), Vec::new());
    let ta = tris(&a_t, &mut ba);
    let tb = tris(&b_t, &mut bb);
    let ia = idx_vec(&a);
    let ib = idx_vec(&b);
    let out: Vec<bool> = py.detach(|| {
        ia.iter()
            .zip(ib.iter())
            .map(|(&x, &y)| geom::tri_tri(&tri_at(ta, x as usize), &tri_at(tb, y as usize)))
            .collect()
    });
    out.into_pyarray(py)
}

/// kinesim.tri_tri(A, B) on two equally long triangle lists
#[pyfunction]
fn tri_tri<'py>(py: Python<'py>, a_t: PyReadonlyArray3<'py, f64>, b_t: PyReadonlyArray3<'py, f64>) -> Bound<'py, PyArray1<bool>> {
    let (mut ba, mut bb) = (Vec::new(), Vec::new());
    let ta = tris(&a_t, &mut ba);
    let tb = tris(&b_t, &mut bb);
    let n = ta.len() / 9;
    let out: Vec<bool> = py.detach(|| (0..n).map(|k| geom::tri_tri(&tri_at(ta, k), &tri_at(tb, k))).collect());
    out.into_pyarray(py)
}

/// simulate.penetrating(TA, TB, tol)
#[pyfunction]
#[pyo3(signature = (ta, tb, tol=0.05))]
fn penetrating<'py>(py: Python<'py>, ta: PyReadonlyArray3<'py, f64>, tb: PyReadonlyArray3<'py, f64>, tol: f64) -> Bound<'py, PyArray1<bool>> {
    let (mut ba, mut bb) = (Vec::new(), Vec::new());
    let sa = tris(&ta, &mut ba);
    let sb = tris(&tb, &mut bb);
    let n = sa.len() / 9;
    let out: Vec<bool> = py.detach(|| (0..n).map(|k| geom::penetrating(&tri_at(sa, k), &tri_at(sb, k), tol)).collect());
    out.into_pyarray(py)
}

/// simulate.penetrating(A[a], B[b], tol) without the gathered copies
#[pyfunction]
#[pyo3(signature = (a_t, b_t, a, b, tol=0.05))]
fn penetrating_idx<'py>(
    py: Python<'py>,
    a_t: PyReadonlyArray3<'py, f64>,
    b_t: PyReadonlyArray3<'py, f64>,
    a: PyReadonlyArray1<'py, i64>,
    b: PyReadonlyArray1<'py, i64>,
    tol: f64,
) -> Bound<'py, PyArray1<bool>> {
    let (mut ba, mut bb) = (Vec::new(), Vec::new());
    let sa = tris(&a_t, &mut ba);
    let sb = tris(&b_t, &mut bb);
    let ia = idx_vec(&a);
    let ib = idx_vec(&b);
    let out: Vec<bool> = py.detach(|| {
        ia.iter()
            .zip(ib.iter())
            .map(|(&x, &y)| geom::penetrating(&tri_at(sa, x as usize), &tri_at(sb, y as usize), tol))
            .collect()
    });
    out.into_pyarray(py)
}

/// simulate.crossing_depth(TA, TB)
#[pyfunction]
fn crossing_depth<'py>(py: Python<'py>, ta: PyReadonlyArray3<'py, f64>, tb: PyReadonlyArray3<'py, f64>) -> Bound<'py, PyArray1<f64>> {
    let (mut ba, mut bb) = (Vec::new(), Vec::new());
    let sa = tris(&ta, &mut ba);
    let sb = tris(&tb, &mut bb);
    let n = sa.len() / 9;
    let out: Vec<f64> = py.detach(|| (0..n).map(|k| geom::crossing_depth(&tri_at(sa, k), &tri_at(sb, k))).collect());
    out.into_pyarray(py)
}

#[pymodule]
fn ks_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(tri_tri, m)?)?;
    m.add_function(wrap_pyfunction!(tri_tri_idx, m)?)?;
    m.add_function(wrap_pyfunction!(penetrating, m)?)?;
    m.add_function(wrap_pyfunction!(penetrating_idx, m)?)?;
    m.add_function(wrap_pyfunction!(crossing_depth, m)?)?;
    grid::register(m)?;
    par::register(m)?;
    route::register(m)?;
    dynf::register(m)?;
    cams::register(m)?;
    cams::register_pt(m)?;
    xform::register(m)?;
    m.add("VERSION", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}

//! cams.section: the outline of a mesh cut by a plane.  The signed distances s = (T - o) @ d come from
//! NumPy; for every triangle whose edges change sign, the two crossing points
//!   tri[a] + u * (tri[b] - tri[a]),  u = s[a] / (s[a] - s[b])     (edges (0,1), (1,2), (2,0))
use numpy::{IntoPyArray, PyArray1, PyArray3, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::prelude::*;

#[pyfunction]
fn section_cut<'py>(
    py: Python<'py>,
    t: PyReadonlyArray3<'py, f64>,
    s: PyReadonlyArray2<'py, f64>,
) -> PyResult<(Bound<'py, PyArray3<f64>>, Bound<'py, PyArray1<i64>>)> {
    let t = t.as_array();
    let s = s.as_array();
    let n = t.shape()[0];
    if t.shape()[1] != 3 || t.shape()[2] != 3 || s.shape() != [n, 3] {
        return Err(pyo3::exceptions::PyValueError::new_err("bad shapes"));
    }
    let mut segs: Vec<f64> = Vec::new();
    let mut keep: Vec<i64> = Vec::new();
    for k in 0..n {
        let mut pts = [[0.0f64; 3]; 3];
        let mut np_ = 0;
        for (a, b) in [(0usize, 1usize), (1, 2), (2, 0)] {
            let (sa, sb) = (s[[k, a]], s[[k, b]]);
            if (sa > 0.0) != (sb > 0.0) {
                let u = sa / (sa - sb);
                for j in 0..3 {
                    pts[np_][j] = t[[k, a, j]] + u * (t[[k, b, j]] - t[[k, a, j]]);
                }
                np_ += 1;
            }
        }
        if np_ == 2 {
            for p in &pts[..2] {
                segs.extend_from_slice(p);
            }
            keep.push(k as i64);
        }
    }
    let m = keep.len();
    let arr = numpy::ndarray::Array3::from_shape_vec((m, 2, 3), segs).unwrap();
    Ok((arr.into_pyarray(py), keep.into_pyarray(py)))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(section_cut, m)?)?;
    Ok(())
}

// ---------------------------------------------------------------- analyze_layout._pt_tri
// smallest distance from points P (n,3) to triangles T (m,3,3), measured only for the point-triangle
// pairs whose box gap is under cap.  Each value is computed with the NumPy expression's own order; the
// minimum of exact values does not depend on the order they are compared in.  NaN follows NumPy (an
// array min containing NaN is NaN) and then Python's min(best, x), which keeps best when x is NaN.

#[inline]
fn npmin(a: f64, b: f64) -> f64 {
    if a.is_nan() || a <= b { a } else { b }
}
#[inline]
fn npmax(a: f64, b: f64) -> f64 {
    if a.is_nan() || a >= b { a } else { b }
}
#[inline]
fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
#[inline]
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}
#[inline]
fn rsum(a: [f64; 3], b: [f64; 3]) -> f64 {
    (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2]
}

/// NumPy's arr.min() over a stream: NaN once any element is NaN
struct NpMin {
    v: f64,
    any: bool,
}
impl NpMin {
    fn new() -> Self {
        NpMin { v: f64::INFINITY, any: false }
    }
    #[inline]
    fn add(&mut self, x: f64) {
        if !self.any {
            self.v = x;
            self.any = true;
        } else if !self.v.is_nan() {
            self.v = npmin(self.v, x);
        }
    }
}
#[inline]
fn pymin(best: f64, x: f64) -> f64 {
    if x < best { x } else { best }
}

#[pyfunction]
#[pyo3(signature = (p, t, cap))]
fn pt_tri(p: PyReadonlyArray2<'_, f64>, t: PyReadonlyArray3<'_, f64>, cap: f64) -> PyResult<f64> {
    let p = p.as_array();
    let t = t.as_array();
    let (n, m) = (p.shape()[0], t.shape()[0]);
    if p.shape()[1] != 3 || t.shape()[1] != 3 || t.shape()[2] != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err("bad shapes"));
    }
    let v = |k: usize, i: usize| [t[[k, i, 0]], t[[k, i, 1]], t[[k, i, 2]]];
    let mut lo = vec![[0.0f64; 3]; m];
    let mut hi = vec![[0.0f64; 3]; m];
    for k in 0..m {
        for j in 0..3 {
            lo[k][j] = npmin(npmin(t[[k, 0, j]], t[[k, 1, j]]), t[[k, 2, j]]);
            hi[k][j] = npmax(npmax(t[[k, 0, j]], t[[k, 1, j]]), t[[k, 2, j]]);
        }
    }
    let cc = cap * cap;
    let mut any_pair = false;
    let mut plane = NpMin::new();
    let mut any_ins = false;
    let mut edge = [NpMin::new(), NpMin::new(), NpMin::new()];
    for a in 0..n {
        let q = [p[[a, 0]], p[[a, 1]], p[[a, 2]]];
        for k in 0..m {
            let mut g = [0.0; 3];
            for j in 0..3 {
                g[j] = npmax(npmax(lo[k][j] - q[j], q[j] - hi[k][j]), 0.0);
            }
            if !(rsum(g, g) < cc) {
                continue;
            }
            any_pair = true;
            let (pa, pb, pc) = (v(k, 0), v(k, 1), v(k, 2));
            let nv = cross(sub(pb, pa), sub(pc, pa));
            let nn = rsum(nv, nv).sqrt();
            if nn > 1e-12 {
                let nu = [nv[0] / nn, nv[1] / nn, nv[2] / nn];
                let dpl = rsum(sub(q, pa), nu);
                let pr = [q[0] - dpl * nu[0], q[1] - dpl * nu[1], q[2] - dpl * nu[2]];
                let side = |x: [f64; 3], y: [f64; 3]| rsum(cross(sub(y, x), sub(pr, x)), nu);
                let (s1, s2, s3) = (side(pa, pb), side(pb, pc), side(pc, pa));
                if (s1 >= 0.0 && s2 >= 0.0 && s3 >= 0.0) || (s1 <= 0.0 && s2 <= 0.0 && s3 <= 0.0) {
                    any_ins = true;
                    plane.add(dpl.abs());
                }
            }
            for (e_i, (x, y)) in [(pa, pb), (pb, pc), (pc, pa)].into_iter().enumerate() {
                let e = sub(y, x);
                let tt = rsum(sub(q, x), e) / npmax(rsum(e, e), 1e-12);
                let tt = npmin(npmax(tt, 0.0), 1.0);
                let f = [x[0] + tt * e[0], x[1] + tt * e[1], x[2] + tt * e[2]];
                let d = sub(q, f);
                edge[e_i].add(rsum(d, d).sqrt());
            }
        }
    }
    if !any_pair {
        return Ok(f64::INFINITY);
    }
    let mut best = f64::INFINITY;
    if any_ins {
        best = pymin(best, plane.v);
    }
    for e in &edge {
        best = pymin(best, e.v);
    }
    Ok(best)
}

pub fn register_pt(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(pt_tri, m)?)?;
    Ok(())
}

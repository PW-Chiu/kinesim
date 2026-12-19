//! lineflow.Route.project: world points -> (position along the conveyor route, signed side offset,
//! height above the conveyor), with NumPy's arithmetic order:
//!   Y @ e (OpenBLAS gemv)          fma(y2, e2, fma(y0, e0, y1 * e1))   (needs hardware FMA);
//!                                  a single point is a plain dot product: (y0 * e0 + y1 * e1) + y2 * e2
//!   einsum("nsk,sk->ns") 2 terms   r0 * t0 + r1 * t1
//!   np.clip(x, 0, len)             min(max(x, 0), len)
//!   np.linalg.norm(off, axis=2)    sqrt(o0 * o0 + o1 * o1)
//!   argmin                         the first smallest
use numpy::{IntoPyArray, PyArray1, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::prelude::*;

#[target_feature(enable = "fma")]
unsafe fn gemv3(y: &[f64; 3], e: &[f64; 3]) -> f64 {
    y[2].mul_add(e[2], y[0].mul_add(e[0], y[1] * e[1]))
}

fn dot3(y: &[f64; 3], e: &[f64; 3]) -> f64 {
    (y[0] * e[0] + y[1] * e[1]) + y[2] * e[2]
}

struct Rt<'a> {
    q: &'a [f64],
    t: &'a [f64],
    len: &'a [f64],
    s0: &'a [f64],
}

#[inline]
fn one(rt: &Rt, b0: f64, b1: f64) -> (f64, f64) {
    let nseg = rt.len.len();
    let mut best = f64::INFINITY;
    let mut bk = 0usize;
    let mut btt = 0.0;
    let mut boff = (0.0, 0.0);
    let mut first = true;
    for s in 0..nseg {
        let r0 = b0 - rt.q[2 * s];
        let r1 = b1 - rt.q[2 * s + 1];
        let mut tt = r0 * rt.t[2 * s] + r1 * rt.t[2 * s + 1];
        tt = tt.max(0.0).min(rt.len[s]);
        let f0 = rt.q[2 * s] + tt * rt.t[2 * s];
        let f1 = rt.q[2 * s + 1] + tt * rt.t[2 * s + 1];
        let o0 = b0 - f0;
        let o1 = b1 - f1;
        let dist = (o0 * o0 + o1 * o1).sqrt();
        if first || dist < best {
            first = false;
            best = dist;
            bk = s;
            btt = tt;
            boff = (o0, o1);
        }
    }
    let s = rt.s0[bk] + btt;
    let cr = rt.t[2 * bk] * boff.1 - rt.t[2 * bk + 1] * boff.0;
    let sg = if cr > 0.0 {
        1.0
    } else if cr < 0.0 {
        -1.0
    } else {
        0.0
    };
    (s, sg * best)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn route_project<'py>(
    py: Python<'py>,
    x: PyReadonlyArray2<'py, f64>,
    o: PyReadonlyArray1<'py, f64>,
    e1: PyReadonlyArray1<'py, f64>,
    e2: PyReadonlyArray1<'py, f64>,
    up: PyReadonlyArray1<'py, f64>,
    h0: f64,
    q: PyReadonlyArray2<'py, f64>,
    t: PyReadonlyArray2<'py, f64>,
    len: PyReadonlyArray1<'py, f64>,
    s0: PyReadonlyArray1<'py, f64>,
) -> PyResult<(Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>, Bound<'py, PyArray1<f64>>)> {
    if !crate::xform::has_fma() {
        return Err(pyo3::exceptions::PyRuntimeError::new_err("no hardware FMA"));
    }
    let v3 = |a: &PyReadonlyArray1<f64>| -> [f64; 3] {
        let v: Vec<f64> = a.as_array().iter().cloned().collect();
        [v[0], v[1], v[2]]
    };
    let (o, e1, e2, up) = (v3(&o), v3(&e1), v3(&e2), v3(&up));
    let xv: Vec<f64> = x.as_array().iter().cloned().collect();
    let qv: Vec<f64> = q.as_array().iter().cloned().collect();
    let tv: Vec<f64> = t.as_array().iter().cloned().collect();
    let lv: Vec<f64> = len.as_array().iter().cloned().collect();
    let sv: Vec<f64> = s0.as_array().iter().cloned().collect();
    let n = xv.len() / 3;
    let (s, d, h) = py.detach(|| {
        let rt = Rt { q: &qv, t: &tv, len: &lv, s0: &sv };
        let point = |k: usize| -> (f64, f64, f64) {
            let y = [xv[3 * k] - o[0], xv[3 * k + 1] - o[1], xv[3 * k + 2] - o[2]];
            let (b0, b1, hh) = if n == 1 {
                (dot3(&y, &e1), dot3(&y, &e2), dot3(&y, &up))
            } else {
                unsafe { (gemv3(&y, &e1), gemv3(&y, &e2), gemv3(&y, &up)) }
            };
            let (s, d) = one(&rt, b0, b1);
            (s, d, hh - h0)
        };
        let res: Vec<(f64, f64, f64)> = if crate::par::threads() > 1 && n >= 4000 {
            use rayon::prelude::*;
            crate::par::run(|| (0..n).into_par_iter().map(point).collect())
        } else {
            (0..n).map(point).collect()
        };
        let mut s = Vec::with_capacity(n);
        let mut d = Vec::with_capacity(n);
        let mut h = Vec::with_capacity(n);
        for (a, b, c) in res {
            s.push(a);
            d.push(b);
            h.push(c);
        }
        (s, d, h)
    });
    Ok((s.into_pyarray(py), d.into_pyarray(py), h.into_pyarray(py)))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(route_project, m)?)?;
    Ok(())
}

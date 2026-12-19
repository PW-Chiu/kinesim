//! Triangle-soup helpers used while preparing a sweep: subdividing long triangles and per-triangle bounds.
use numpy::ndarray::{Array2, Array3};
use numpy::{IntoPyArray, PyUntypedArrayMethods, PyArray1, PyArray2, PyArray3, PyReadonlyArray3};
use pyo3::prelude::*;

use crate::tris;

/// mechanism._template(n): barycentric weights of the n*n sub-triangles, (m, 3, 3)
fn template(n: i64) -> Vec<[[f64; 3]; 3]> {
    let nf = n as f64;
    let p = |i: i64, j: i64| [((n - i - j) as f64) / nf, (i as f64) / nf, (j as f64) / nf];
    let mut w = Vec::new();
    for a in 0..n {
        for b in 0..(n - a) {
            w.push([p(a, b), p(a + 1, b), p(a, b + 1)]);
            if b < n - a - 1 {
                w.push([p(a + 1, b), p(a + 1, b + 1), p(a, b + 1)]);
            }
        }
    }
    w
}

/// mechanism.subdivide(T, emax) as (T2, source triangle of each new one), or None when nothing is split.
/// Same order as the Python: unsplit triangles first, then by split count, each source in order.
#[pyfunction]
fn subdivide<'py>(
    py: Python<'py>,
    t: PyReadonlyArray3<'py, f64>,
    emax: f64,
) -> PyResult<Option<(Bound<'py, PyArray3<f64>>, Bound<'py, PyArray1<i64>>)>> {
    let mut buf = Vec::new();
    let tv = tris(&t, &mut buf);
    let nt = tv.len() / 9;
    let res = py.detach(|| {
        let mut n = vec![1i64; nt];
        let mut any = false;
        for k in 0..nt {
            let v = &tv[9 * k..9 * k + 9];
            // np.linalg.norm(T[:, [1, 2, 0]] - T, axis=2).max(1)
            let mut l = [0.0f64; 3];
            for (q, (a, b)) in [(1usize, 0usize), (2, 1), (0, 2)].into_iter().enumerate() {
                let d0 = v[3 * a] - v[3 * b];
                let d1 = v[3 * a + 1] - v[3 * b + 1];
                let d2 = v[3 * a + 2] - v[3 * b + 2];
                l[q] = (d0 * d0 + d1 * d1 + d2 * d2).sqrt();
            }
            let e = l[0].max(l[1]).max(l[2]);
            let c = (e / emax - 1e-9).ceil();
            let m = if c > 1.0 { c as i64 } else { 1 };
            n[k] = m;
            any |= m > 1;
        }
        if !any {
            return None;
        }
        let mut out: Vec<f64> = Vec::new();
        let mut src: Vec<i64> = Vec::new();
        for k in 0..nt {
            if n[k] == 1 {
                out.extend_from_slice(&tv[9 * k..9 * k + 9]);
                src.push(k as i64);
            }
        }
        let mut ks: Vec<i64> = n.iter().cloned().filter(|&m| m > 1).collect();
        ks.sort_unstable();
        ks.dedup();
        for &m in &ks {
            let w = template(m);
            for k in 0..nt {
                if n[k] != m {
                    continue;
                }
                let v = &tv[9 * k..9 * k + 9];
                for sub in &w {
                    for vert in sub {
                        for c in 0..3 {
                            // einsum("mvw,iwc->imvc"): left-to-right over w
                            out.push(vert[0] * v[c] + vert[1] * v[3 + c] + vert[2] * v[6 + c]);
                        }
                    }
                    src.push(k as i64);
                }
            }
        }
        Some((out, src))
    });
    Ok(match res {
        None => None,
        Some((out, src)) => {
            let m = src.len();
            Some((Array3::from_shape_vec((m, 3, 3), out).unwrap().into_pyarray(py), src.into_pyarray(py)))
        }
    })
}

/// (T.min(1), T.max(1)) of an (n, 3, 3) soup
#[pyfunction]
fn bounds<'py>(py: Python<'py>, t: PyReadonlyArray3<'py, f64>) -> (Bound<'py, PyArray2<f64>>, Bound<'py, PyArray2<f64>>) {
    let mut buf = Vec::new();
    let tv = tris(&t, &mut buf);
    let n = tv.len() / 9;
    let (mn, mx) = py.detach(|| {
        let mut mn = vec![0.0; 3 * n];
        let mut mx = vec![0.0; 3 * n];
        let one = |tv: &[f64], mn: &mut [f64], mx: &mut [f64]| {
            for k in 0..tv.len() / 9 {
                let v = &tv[9 * k..9 * k + 9];
                for d in 0..3 {
                    mn[3 * k + d] = v[d].min(v[3 + d]).min(v[6 + d]);
                    mx[3 * k + d] = v[d].max(v[3 + d]).max(v[6 + d]);
                }
            }
        };
        if crate::par::worth(n) {
            use rayon::prelude::*;
            let ch = 16384;
            crate::par::run(|| {
                mn.par_chunks_mut(3 * ch)
                    .zip(mx.par_chunks_mut(3 * ch))
                    .zip(tv.par_chunks(9 * ch))
                    .for_each(|((a, b), t)| one(t, a, b))
            });
        } else {
            one(tv, &mut mn, &mut mx);
        }
        (mn, mx)
    });
    (
        Array2::from_shape_vec((n, 3), mn).unwrap().into_pyarray(py),
        Array2::from_shape_vec((n, 3), mx).unwrap().into_pyarray(py),
    )
}


/// X @ R.T + t for points X (..., 3): the product as NumPy's matmul computes it here (OpenBLAS:
/// fma(x2, r2, fma(x1, r1, x0 * r0))), then the translation added
#[pyfunction]
#[pyo3(signature = (x, r, t=None))]
fn transform<'py>(
    py: Python<'py>,
    x: numpy::PyReadonlyArrayDyn<'py, f64>,
    r: numpy::PyReadonlyArray2<'py, f64>,
    t: Option<numpy::PyReadonlyArray1<'py, f64>>,
) -> PyResult<Bound<'py, numpy::PyArrayDyn<f64>>> {
    let shape: Vec<usize> = x.shape().to_vec();
    if shape.last() != Some(&3) {
        return Err(pyo3::exceptions::PyValueError::new_err("last axis must be 3"));
    }
    let xbuf: Vec<f64>;
    let xv: &[f64] = match x.as_slice() {
        Ok(s) => s,
        Err(_) => {
            xbuf = x.as_array().iter().cloned().collect();
            &xbuf
        }
    };
    let rr: Vec<f64> = r.as_array().iter().cloned().collect();
    let tt: Option<[f64; 3]> = t.map(|a| { let v: Vec<f64> = a.as_array().iter().cloned().collect(); [v[0], v[1], v[2]] });
    if !has_fma() {
        return Err(pyo3::exceptions::PyRuntimeError::new_err("no hardware FMA"));
    }
    let out = py.detach(|| unsafe { transform_fma(xv, &rr, tt) });
    Ok(numpy::ndarray::ArrayD::from_shape_vec(shape, out).unwrap().into_pyarray(py))
}

/// true when the CPU fuses multiply-add in hardware (MinGW's software fma() rounds twice, NumPy's
/// OpenBLAS uses the instruction)
pub fn has_fma() -> bool {
    std::is_x86_feature_detected!("fma")
}

#[target_feature(enable = "fma")]
unsafe fn transform_rows(xv: &[f64], rr: &[f64], tt: Option<[f64; 3]>, o: &mut [f64]) {
    for k in 0..xv.len() / 3 {
        let (x0, x1, x2) = (xv[3 * k], xv[3 * k + 1], xv[3 * k + 2]);
        for j in 0..3 {
            let v = x2.mul_add(rr[3 * j + 2], x1.mul_add(rr[3 * j + 1], x0 * rr[3 * j]));
            o[3 * k + j] = match tt {
                Some(t) => v + t[j],
                None => v,
            };
        }
    }
}

unsafe fn transform_fma(xv: &[f64], rr: &[f64], tt: Option<[f64; 3]>) -> Vec<f64> {
    let mut o = vec![0.0; xv.len()];
    if crate::par::worth(xv.len() / 9) {
        use rayon::prelude::*;
        let ch = 3 * 16384;
        crate::par::run(|| {
            o.par_chunks_mut(ch).zip(xv.par_chunks(ch)).for_each(|(oc, xc)| unsafe { transform_rows(xc, rr, tt, oc) })
        });
    } else {
        transform_rows(xv, rr, tt, &mut o);
    }
    o
}

#[pyfunction]
fn hardware_fma() -> bool {
    has_fma()
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(subdivide, m)?)?;
    m.add_function(wrap_pyfunction!(bounds, m)?)?;
    m.add_function(wrap_pyfunction!(transform, m)?)?;
    m.add_function(wrap_pyfunction!(hardware_fma, m)?)?;
    Ok(())
}

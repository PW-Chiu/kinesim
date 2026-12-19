//! dynamics.forces_numpy: contact force, torque and sum of normal forces between a workpiece (a cylinder)
//! and the surface points of one body, step by step as the NumPy code computes them:
//!   (m, 3) @ (3, 3)       m >= 2: fma(x2, b2, fma(x1, b1, x0 * b0))
//!                         m == 1, B a transposed view (x @ R.T): fma(x2, b2, fma(x0, b0, x1 * b1))
//!                         m == 1, B row-major (x @ Q): (x0 * b0 + x1 * b1) + x2 * b2
//!   3-term row sums, norm left to right; (m, 3).sum(0) row after row; f.sum() NumPy's pairwise sum
//!   np.maximum / np.minimum: NaN wins, else (a >= b ? a : b) / (a <= b ? a : b)
use numpy::{PyReadonlyArray1, PyReadonlyArray2, PyReadwriteArray1};
use pyo3::prelude::*;

#[inline]
fn npmax(a: f64, b: f64) -> f64 {
    if a.is_nan() || (a >= b) { a } else { b }
}
#[inline]
fn npmin(a: f64, b: f64) -> f64 {
    if a.is_nan() || (a <= b) { a } else { b }
}

/// NumPy's pairwise summation of a contiguous float64 array (umath loops, PW_BLOCKSIZE 128)
pub fn pairwise(a: &[f64]) -> f64 {
    let n = a.len();
    if n < 8 {
        let mut r = 0.0;
        for &x in a {
            r += x;
        }
        r
    } else if n <= 128 {
        let mut r = [a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]];
        let mut i = 8;
        while i < n - n % 8 {
            for j in 0..8 {
                r[j] += a[i + j];
            }
            i += 8;
        }
        let mut res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        while i < n {
            res += a[i];
            i += 1;
        }
        res
    } else {
        let mut n2 = n / 2;
        n2 -= n2 % 8;
        pairwise(&a[..n2]) + pairwise(&a[n2..])
    }
}

#[inline]
fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

type M3 = [[f64; 3]; 3];

/// out[j] = sum_k x[k] * b[k][j], in the order NumPy's matmul uses (see the top of this file)
#[inline]
#[target_feature(enable = "fma")]
unsafe fn mmb(x: [f64; 3], b: &M3, single: bool, b_rowmajor: bool) -> [f64; 3] {
    let mut o = [0.0; 3];
    for j in 0..3 {
        o[j] = if single && b_rowmajor {
            (x[0] * b[0][j] + x[1] * b[1][j]) + x[2] * b[2][j]
        } else if single {
            x[2].mul_add(b[2][j], x[0].mul_add(b[0][j], x[1] * b[1][j]))
        } else {
            x[2].mul_add(b[2][j], x[1].mul_add(b[1][j], x[0] * b[0][j]))
        };
    }
    o
}

struct Prm {
    rgt: M3,   // Rg.T  (x @ Rg.T)
    tg: [f64; 3],
    rnt: M3,   // Rn.T
    tn: [f64; 3],
    c: [f64; 3],
    q: M3,     // Q     ((pw - c) @ Q)
    qt: M3,    // Q.T   (nl @ Q.T)
    v: [f64; 3],
    w: [f64; 3],
    rm: f64,
    h2: f64,
    kk: f64,
    cd: f64,
    kt: f64,
    mu: f64,
    mur: f64,
    dt: f64,
    stat: bool,
}

/// first pass for one candidate: world point, cylinder-frame point, radius
#[target_feature(enable = "fma")]
unsafe fn pass1(x: [f64; 3], p: &Prm, single: bool) -> ([f64; 3], [f64; 3], f64) {
    let mut y = mmb(x, &p.rgt, single, false);
    for j in 0..3 {
        y[j] += p.tg[j];
    }
    let d = [y[0] - p.c[0], y[1] - p.c[1], y[2] - p.c[2]];
    let l = mmb(d, &p.q, single, true);
    (y, l, l[0].hypot(l[1]))
}

/// second pass for one point inside the workpiece: contact force, its torque, the normal force
#[target_feature(enable = "fma")]
unsafe fn pass2(x: [f64; 3], y: [f64; 3], l: [f64; 3], r: f64, axr: [f64; 3], d0: Option<f64>, p: &Prm,
                single: bool) -> ([f64; 3], [f64; 3], f64) {
    let dr = p.rm - r;
    let dtop = p.h2 - l[2];
    let dbot = l[2] + p.h2;
    let mut depth = npmin(dr, npmin(dtop, dbot));
    let rad = (dr <= dtop) & (dr <= dbot);
    let nl = if rad {
        let rs = npmax(r, 1e-9);
        [l[0] / rs, l[1] / rs, 0.0]
    } else if dtop < dbot {
        [0.0, 0.0, 1.0]
    } else {
        [0.0, 0.0, -1.0]
    };
    let n = mmb(nl, &p.qt, single, false);
    if let Some(d0) = d0 {
        depth = npmax(depth - d0, 0.0);
    }
    let venv = if p.stat {
        [0.0; 3]
    } else {
        let mut z = mmb(x, &p.rnt, single, false);
        for j in 0..3 {
            z[j] = ((z[j] + p.tn[j]) - y[j]) / p.dt;
        }
        z
    };
    let arm = [y[0] - p.c[0], y[1] - p.c[1], y[2] - p.c[2]];
    let cw = cross(p.w, arm);
    let vrel = [(p.v[0] + cw[0]) - venv[0], (p.v[1] + cw[1]) - venv[1], (p.v[2] + cw[2]) - venv[2]];
    let sep = -((vrel[0] * n[0] + vrel[1] * n[1]) + vrel[2] * n[2]);
    let f = npmax(0.0, p.kk * depth - p.cd * sep);
    let fnn = [-f * n[0], -f * n[1], -f * n[2]];
    let vt = [vrel[0] + sep * n[0], vrel[1] + sep * n[1], vrel[2] + sep * n[2]];
    let isr = (axr[0].abs() + axr[1].abs()) + axr[2].abs() > 0.0;
    let dva = (vt[0] * axr[0] + vt[1] * axr[1]) + vt[2] * axr[2];
    let va0 = [dva * axr[0], dva * axr[1], dva * axr[2]];
    let (va, vr) = if isr { (va0, [vt[0] - va0[0], vt[1] - va0[1], vt[2] - va0[2]]) } else { (vt, [0.0; 3]) };
    let mut ft3 = [0.0f64; 3];
    for (vv, mu_) in [(va, p.mu), (vr, p.mur)] {
        let vn = ((vv[0] * vv[0] + vv[1] * vv[1]) + vv[2] * vv[2]).sqrt();
        let ft = npmin(mu_ * f, p.kt * vn);
        let s = ft / npmax(vn, 1e-9);
        for j in 0..3 {
            ft3[j] -= s * vv[j];
        }
    }
    let fc = [fnn[0] + ft3[0], fnn[1] + ft3[1], fnn[2] + ft3[2]];
    (fc, cross(arm, fc), f)
}

/// map over 0..n, in parallel when it pays; the output keeps the order
fn pmap<T: Send, F: Fn(usize) -> T + Sync + Send>(n: usize, f: F) -> Vec<T> {
    if crate::par::threads() > 1 && n >= 8192 {
        use rayon::prelude::*;
        crate::par::run(|| (0..n).into_par_iter().with_min_len(2048).map(&f).collect())
    } else {
        (0..n).map(f).collect()
    }
}

#[pyfunction]
#[pyo3(signature = (pall, axall, ignore, idx, par))]
fn forces<'py>(
    py: Python<'py>,
    pall: PyReadonlyArray2<'py, f64>,
    axall: PyReadonlyArray2<'py, f64>,
    ignore: Option<PyReadwriteArray1<'py, f64>>,
    idx: PyReadonlyArray1<'py, i64>,
    par: PyReadonlyArray1<'py, f64>,
) -> PyResult<([f64; 3], [f64; 3], f64)> {
    if !crate::xform::has_fma() {
        return Err(pyo3::exceptions::PyRuntimeError::new_err("no hardware FMA"));
    }
    let pa = pall.as_array();
    let ax = axall.as_array();
    let idx = idx.as_array();
    let p: Vec<f64> = par.as_array().iter().cloned().collect();
    if p.len() < 51 || pa.shape()[1] != 3 || ax.shape()[1] != 3 {
        return Err(pyo3::exceptions::PyValueError::new_err("bad shapes"));
    }
    let m3 = |o: usize, tr: bool| -> M3 {
        let mut b = [[0.0; 3]; 3];
        for k in 0..3 {
            for j in 0..3 {
                b[k][j] = if tr { p[o + 3 * j + k] } else { p[o + 3 * k + j] };
            }
        }
        b
    };
    let prm = Prm {
        rgt: m3(0, true), tg: [p[9], p[10], p[11]], rnt: m3(12, true), tn: [p[21], p[22], p[23]],
        c: [p[24], p[25], p[26]], q: m3(27, false), qt: m3(27, true), v: [p[36], p[37], p[38]],
        w: [p[39], p[40], p[41]], rm: p[42], h2: p[43] / 2.0, kk: p[44], cd: p[45], kt: p[46], mu: p[47],
        mur: p[48], dt: p[49], stat: p[50] != 0.0,
    };
    let m = idx.len();
    let n_all = pa.shape()[0] as i64;
    let mut ks = Vec::with_capacity(m);
    for &i in idx.iter() {
        if i < -n_all || i >= n_all {
            return Err(pyo3::exceptions::PyIndexError::new_err("index out of range"));
        }
        ks.push(if i < 0 { (i + n_all) as usize } else { i as usize });
    }
    let pbuf: Vec<f64>;
    let pflat: &[f64] = match pall.as_slice() {
        Ok(x) => x,
        Err(_) => {
            pbuf = pa.iter().cloned().collect();
            &pbuf
        }
    };
    let pt = |k: usize| [pflat[3 * k], pflat[3 * k + 1], pflat[3 * k + 2]];
    let single = m == 1;
    let (rm_, h2_) = (prm.rm, prm.h2);
    // pass 1 keeps only whether each point is inside; pass 2 recomputes the same numbers for the few inside
    // points (deterministic: the same inputs give the same bits), instead of storing them all
    let inside: Vec<bool> = py.detach(|| {
        pmap(m, |a| {
            let (_, l, r) = unsafe { pass1(pt(ks[a]), &prm, single) };
            (r < rm_) & (l[2].abs() < h2_)
        })
    });
    let mut d0: Option<Vec<f64>> = None;
    if let Some(mut ig) = ignore {
        let mut g = ig.as_array_mut();
        let ng = g.len() as i64;
        let ati = |i: i64| if i < 0 { (i + ng) as usize } else { i as usize };
        for (a, &i) in idx.iter().enumerate() {
            if !inside[a] {
                g[ati(i)] = 0.0;
            }
        }
        d0 = Some(idx.iter().enumerate().filter(|(a, _)| inside[*a]).map(|(_, &i)| g[ati(i)]).collect());
    }
    let ins: Vec<usize> = (0..m).filter(|&a| inside[a]).collect();
    let mi = ins.len();
    if mi == 0 {
        return Ok(([0.0; 3], [0.0; 3], 0.0));
    }
    let single_i = mi == 1;
    let axs: Vec<[f64; 3]> = ins.iter().map(|&a| [ax[[ks[a], 0]], ax[[ks[a], 1]], ax[[ks[a], 2]]]).collect();
    let out: Vec<([f64; 3], [f64; 3], f64)> = py.detach(|| {
        pmap(mi, |b| {
            let a = ins[b];
            let x = pt(ks[a]);
            unsafe {
                let (y, l, r) = pass1(x, &prm, single);
                pass2(x, y, l, r, axs[b], d0.as_ref().map(|d| d[b]), &prm, single_i)
            }
        })
    });
    // the sums in NumPy's order: (m, 3).sum(0) row after row, f.sum() pairwise
    let mut fsum = out[0].0;
    let mut tsum = out[0].1;
    for o in &out[1..] {
        for j in 0..3 {
            fsum[j] += o.0[j];
            tsum[j] += o.1[j];
        }
    }
    let fs: Vec<f64> = out.iter().map(|o| o.2).collect();
    Ok((fsum, tsum, pairwise(&fs)))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(forces, m)?)?;
    Ok(())
}


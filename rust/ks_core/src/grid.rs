//! Broad phase of mechanism.collide_grid: the hashed uniform grid, the adaptive refinement of crowded
//! cells and the candidate chunks, in exactly the order mechanism._cell_pairs yields them, so that the
//! early exit (first=True) stops at the same chunk and returns the same pairs.  The exclusion and
//! "touching is not a hit" filters stay in Python and are called once per chunk, as before.
use numpy::{IntoPyArray, PyArray1, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::prelude::*;
use pyo3::types::PyTuple;

use crate::geom;
use crate::tri_at;

const CH: usize = 2_000_000;

/// sorted cell table of a triangle subset (mechanism.grid_of): (triangle, unique key, start, count)
pub struct Grid {
    pub i: Vec<i64>,
    pub u: Vec<i64>,
    pub st: Vec<i64>,
    pub c: Vec<i64>,
}

/// a grid table seen without copying (a static set's table lives in NumPy arrays for the whole sweep)
pub struct GridRef<'a> {
    pub i: &'a [i64],
    pub u: &'a [i64],
    pub st: &'a [i64],
    pub c: &'a [i64],
}

impl Grid {
    pub fn view(&self) -> GridRef<'_> {
        GridRef { i: &self.i, u: &self.u, st: &self.st, c: &self.c }
    }
}

#[inline]
fn hkey(x: i64, y: i64, z: i64) -> i64 {
    x.wrapping_mul(73856093) ^ y.wrapping_mul(19349663) ^ z.wrapping_mul(83492791)
}

/// cells of one triangle, x fastest, then y, then z (mechanism._cells)
#[inline]
fn cells_of(t: &[f64], s: i64, cell: f64, out: &mut Vec<(i64, i64)>) {
    let tr = tri_at(t, s as usize);
    let mut lo = [0i64; 3];
    let mut sz = [0i64; 3];
    for d in 0..3 {
        let mn = tr[0][d].min(tr[1][d]).min(tr[2][d]);
        let mx = tr[0][d].max(tr[1][d]).max(tr[2][d]);
        lo[d] = (mn / cell).floor() as i64;
        sz[d] = (mx / cell).floor() as i64 - lo[d] + 1;
    }
    for iz in 0..sz[2] {
        for iy in 0..sz[1] {
            for ix in 0..sz[0] {
                out.push((hkey(lo[0] + ix, lo[1] + iy, lo[2] + iz), s));
            }
        }
    }
}

/// mechanism._cells + grid_of over triangles t[sel]
pub fn grid_of(t: &[f64], sel: &[i64], cell: f64) -> Grid {
    use rayon::prelude::*;
    let ent: Vec<(i64, i64)> = if crate::par::worth(sel.len()) {
        crate::par::run(|| {
            let parts: Vec<Vec<(i64, i64)>> = sel
                .par_chunks(8192)
                .map(|ch| {
                    let mut v = Vec::with_capacity(ch.len() * 2);
                    for &s in ch {
                        cells_of(t, s, cell, &mut v);
                    }
                    v
                })
                .collect();
            parts.concat()
        })
    } else {
        let mut v = Vec::with_capacity(sel.len() * 2);
        for &s in sel {
            cells_of(t, s, cell, &mut v);
        }
        v
    };
    // np.argsort(kind="stable") by key: sorting (key, position) gives the same order and needs no
    // stable sort
    let mut ord: Vec<(i64, u32)> = ent.iter().enumerate().map(|(k, e)| (e.0, k as u32)).collect();
    if crate::par::worth(ord.len()) {
        crate::par::run(|| ord.par_sort_unstable());
    } else {
        ord.sort_unstable();
    }
    let mut g = Grid { i: Vec::with_capacity(ord.len()), u: Vec::new(), st: Vec::new(), c: Vec::new() };
    for (k, &(key, pos)) in ord.iter().enumerate() {
        g.i.push(ent[pos as usize].1);
        if k == 0 || ord[k - 1].0 != key {
            g.u.push(key);
            g.st.push(k as i64);
            g.c.push(1);
        } else {
            *g.c.last_mut().unwrap() += 1;
        }
    }
    g
}

pub struct Ctx<'a> {
    pub a: &'a [f64],
    pub b: &'a [f64],
    pub amn: &'a [f64],
    pub amx: &'a [f64],
    pub bmn: &'a [f64],
    pub bmx: &'a [f64],
    pub lim: i64,
}

/// max over the subset of the per-triangle extent (np.ptp(T[s], axis=1).max())
fn extent(t: &[f64], s: &[i64]) -> f64 {
    let mut e = 0.0f64;
    let mut any = false;
    for &k in s {
        let tr = tri_at(t, k as usize);
        for d in 0..3 {
            let mn = tr[0][d].min(tr[1][d]).min(tr[2][d]);
            let mx = tr[0][d].max(tr[1][d]).max(tr[2][d]);
            let v = mx - mn;
            if !any || v > e {
                e = v;
                any = true;
            }
        }
    }
    e
}

#[inline]
fn box_overlap(c: &Ctx, a: usize, b: usize) -> bool {
    for d in 0..3 {
        if !(c.amn[3 * a + d] <= c.bmx[3 * b + d] && c.amx[3 * a + d] >= c.bmn[3 * b + d]) {
            return false;
        }
    }
    true
}

/// mechanism._cell_pairs.  `emit` gets each candidate chunk and returns true to stop.
pub fn cell_pairs<F: FnMut(Vec<i64>, Vec<i64>) -> PyResult<bool>>(
    c: &Ctx,
    sa: &[i64],
    sb: &[i64],
    cell: f64,
    depth: u32,
    bgrid: Option<&GridRef>,
    emit: &mut F,
) -> PyResult<bool> {
    if depth > 0 {
        let ext = extent(c.a, sa).max(extent(c.b, sb));
        if ext > 4.0 * cell {
            let rows = std::cmp::max(1, CH / std::cmp::max(sb.len(), 1));
            let mut r0 = 0;
            while r0 < sa.len() {
                let aa = &sa[r0..std::cmp::min(r0 + rows, sa.len())];
                let (mut oa, mut ob) = (Vec::new(), Vec::new());
                for &x in aa {
                    for &y in sb {
                        if box_overlap(c, x as usize, y as usize) {
                            oa.push(x);
                            ob.push(y);
                        }
                    }
                }
                if !oa.is_empty() && emit(oa, ob)? {
                    return Ok(true);
                }
                r0 += rows;
            }
            return Ok(false);
        }
    }
    let ga_own = grid_of(c.a, sa, cell);
    let ga = ga_own.view();
    let gb_own;
    let gb_view;
    let gb: &GridRef = match bgrid {
        Some(g) => g,
        None => {
            gb_own = grid_of(c.b, sb, cell);
            gb_view = gb_own.view();
            &gb_view
        }
    };
    // np.intersect1d(ua, ub, return_indices=True) on two sorted unique lists
    let (mut xa, mut xb) = (Vec::new(), Vec::new());
    let (mut p, mut q) = (0usize, 0usize);
    while p < ga.u.len() && q < gb.u.len() {
        if ga.u[p] < gb.u[q] {
            p += 1;
        } else if ga.u[p] > gb.u[q] {
            q += 1;
        } else {
            xa.push(p);
            xb.push(q);
            p += 1;
            q += 1;
        }
    }
    let ncom = xa.len();
    let load: Vec<i64> = (0..ncom).map(|k| ga.c[xa[k]] * gb.c[xb[k]]).collect();
    let small: Vec<bool> = (0..ncom).map(|k| load[k] <= c.lim || cell < 0.6 || depth >= 5).collect();
    let sel: Vec<usize> = (0..ncom).filter(|&k| small[k]).collect();
    if !sel.is_empty() {
        let mut cs: Vec<i64> = Vec::with_capacity(sel.len());
        let mut acc = 0i64;
        for &s in &sel {
            acc += load[s];
            cs.push(acc);
        }
        let mut start = 0usize;
        while start < sel.len() {
            let target = (if start > 0 { cs[start - 1] } else { 0 }) + CH as i64;
            // np.searchsorted(cs, target, side="right")
            let mut end = cs.partition_point(|&v| v <= target);
            end = std::cmp::max(end, start + 1);
            let (mut oa, mut ob) = (Vec::new(), Vec::new());
            for &s in &sel[start..end] {
                let (a0, na) = (ga.st[xa[s]] as usize, ga.c[xa[s]] as usize);
                let (b0, nb) = (gb.st[xb[s]] as usize, gb.c[xb[s]] as usize);
                for x in 0..na {
                    let av = ga.i[a0 + x];
                    for y in 0..nb {
                        oa.push(av);
                        ob.push(gb.i[b0 + y]);
                    }
                }
            }
            if emit(oa, ob)? {
                return Ok(true);
            }
            start = end;
        }
    }
    for k in 0..ncom {
        if small[k] {
            continue;
        }
        let (a0, na) = (ga.st[xa[k]] as usize, ga.c[xa[k]] as usize);
        let (b0, nb) = (gb.st[xb[k]] as usize, gb.c[xb[k]] as usize);
        if cell_pairs(c, &ga.i[a0..a0 + na], &gb.i[b0..b0 + nb], cell / 4.0, depth + 1, None, emit)? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn flat3<'a>(a: &'a PyReadonlyArray3<'a, f64>, buf: &'a mut Vec<f64>) -> &'a [f64] {
    crate::tris(a, buf)
}

fn flat2<'a>(a: &'a PyReadonlyArray2<'a, f64>, buf: &'a mut Vec<f64>) -> &'a [f64] {
    match a.as_slice() {
        Ok(s) => s,
        Err(_) => {
            *buf = a.as_array().iter().cloned().collect();
            &buf[..]
        }
    }
}

fn vec_i64(a: &PyReadonlyArray1<i64>) -> Vec<i64> {
    match a.as_slice() {
        Ok(s) => s.to_vec(),
        Err(_) => a.as_array().iter().cloned().collect(),
    }
}

/// The candidate loop of mechanism.collide_grid (CPU path): returns the hit pairs found, before the
/// final de-duplication, which the caller does as before.
#[pyfunction]
#[pyo3(signature = (a_t, b_t, sa, sb, bgrid, cell, amn, amx, bmn, bmx, excl, accept, first, lim=4000))]
#[allow(clippy::too_many_arguments)]
fn cell_loop<'py>(
    py: Python<'py>,
    a_t: PyReadonlyArray3<'py, f64>,
    b_t: PyReadonlyArray3<'py, f64>,
    sa: PyReadonlyArray1<'py, i64>,
    sb: Option<PyReadonlyArray1<'py, i64>>,
    bgrid: Option<Bound<'py, PyTuple>>,
    cell: f64,
    amn: PyReadonlyArray2<'py, f64>,
    amx: PyReadonlyArray2<'py, f64>,
    bmn: PyReadonlyArray2<'py, f64>,
    bmx: PyReadonlyArray2<'py, f64>,
    excl: Option<Bound<'py, PyAny>>,
    accept: Option<Bound<'py, PyAny>>,
    first: bool,
    lim: i64,
) -> PyResult<(Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>)> {
    let (mut b1, mut b2, mut b3, mut b4, mut b5, mut b6) = (vec![], vec![], vec![], vec![], vec![], vec![]);
    let ta = flat3(&a_t, &mut b1);
    let tb = flat3(&b_t, &mut b2);
    let c = Ctx {
        a: ta,
        b: tb,
        amn: flat2(&amn, &mut b3),
        amx: flat2(&amx, &mut b4),
        bmn: flat2(&bmn, &mut b5),
        bmx: flat2(&bmx, &mut b6),
        lim,
    };
    let nb = (tb.len() / 9) as i64;
    let sa_v = vec_i64(&sa);
    let sb_v = sb.as_ref().map(vec_i64).unwrap_or_default();
    // the static grid table: borrowed from its NumPy arrays (it can hold millions of entries)
    let mut garr: Vec<PyReadonlyArray1<i64>> = Vec::new();
    if let Some(t) = &bgrid {
        for k in 0..4 {
            garr.push(t.get_item(k)?.cast::<PyArray1<i64>>()?.readonly());
        }
    }
    let gsl: Vec<&[i64]> = garr.iter().map(|a| a.as_slice()).collect::<Result<_, _>>()?;
    let grid = if gsl.len() == 4 { Some(GridRef { i: gsl[0], u: gsl[1], st: gsl[2], c: gsl[3] }) } else { None };
    let (mut out_a, mut out_b): (Vec<i64>, Vec<i64>) = (Vec::new(), Vec::new());
    let mut emit = |a: Vec<i64>, b: Vec<i64>| -> PyResult<bool> {
        // box overlap, then the same pair met in several cells once (sorted by a * (nB + 1) + b)
        let mut k: Vec<i64> = a
            .iter()
            .zip(b.iter())
            .filter(|(&x, &y)| box_overlap(&c, x as usize, y as usize))
            .map(|(&x, &y)| x * (nb + 1) + y)
            .collect();
        k.sort_unstable();
        k.dedup();
        let mut a: Vec<i64> = k.iter().map(|v| v / (nb + 1)).collect();
        let mut b: Vec<i64> = k.iter().map(|v| v % (nb + 1)).collect();
        if let Some(f) = &excl {
            if !a.is_empty() {
                let r = f.call1((a.clone().into_pyarray(py), b.clone().into_pyarray(py)))?;
                let m = r.cast::<PyArray1<bool>>()?.readonly();
                let m = m.as_slice()?;
                let (mut a2, mut b2) = (Vec::with_capacity(a.len()), Vec::with_capacity(b.len()));
                for q in 0..a.len() {
                    if !m[q] {
                        a2.push(a[q]);
                        b2.push(b[q]);
                    }
                }
                a = a2;
                b = b2;
            }
        }
        if a.is_empty() {
            return Ok(false);
        }
        let mut h: Vec<bool> = py.detach(|| {
            let f = |(&x, &y): (&i64, &i64)| geom::tri_tri(&tri_at(ta, x as usize), &tri_at(tb, y as usize));
            if crate::par::worth(a.len()) {
                use rayon::prelude::*;
                crate::par::run(|| a.par_iter().zip(b.par_iter()).map(f).collect())
            } else {
                a.iter().zip(b.iter()).map(f).collect()
            }
        });
        if let Some(f) = &accept {
            let kk: Vec<usize> = (0..h.len()).filter(|&q| h[q]).collect();
            if !kk.is_empty() {
                let ka: Vec<i64> = kk.iter().map(|&q| a[q]).collect();
                let kb: Vec<i64> = kk.iter().map(|&q| b[q]).collect();
                let r = f.call1((ka.into_pyarray(py), kb.into_pyarray(py)))?;
                let m = r.cast::<PyArray1<bool>>()?.readonly();
                let m = m.as_slice()?;
                for (j, &q) in kk.iter().enumerate() {
                    if !m[j] {
                        h[q] = false;
                    }
                }
            }
        }
        let mut any = false;
        for q in 0..h.len() {
            if h[q] {
                out_a.push(a[q]);
                out_b.push(b[q]);
                any = true;
            }
        }
        Ok(any && first)
    };
    cell_pairs(&c, &sa_v, &sb_v, cell, 0, grid.as_ref(), &mut emit)?;
    Ok((out_a.into_pyarray(py), out_b.into_pyarray(py)))
}

/// mechanism.grid_of(T, sel, cell) -> (i, u, st, c)
#[pyfunction]
fn grid_table<'py>(
    py: Python<'py>,
    t: PyReadonlyArray3<'py, f64>,
    sel: PyReadonlyArray1<'py, i64>,
    cell: f64,
) -> (Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>, Bound<'py, PyArray1<i64>>) {
    let mut buf = Vec::new();
    let tt = flat3(&t, &mut buf);
    let s = vec_i64(&sel);
    let g = py.detach(|| grid_of(tt, &s, cell));
    (g.i.into_pyarray(py), g.u.into_pyarray(py), g.st.into_pyarray(py), g.c.into_pyarray(py))
}

pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(cell_loop, m)?)?;
    m.add_function(wrap_pyfunction!(grid_table, m)?)?;
    Ok(())
}

//! Exact per-pair triangle tests.  Each function is the NumPy formula of the Python module written out
//! for one pair, keeping NumPy's order of operations (np.cross, einsum dot products summed left to right,
//! np.linalg.norm as sqrt of the left-to-right sum of squares), so the answers are bit-for-bit the same.
use crate::V3;

#[inline(always)]
pub fn sub(a: &V3, b: &V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline(always)]
pub fn cross(a: &V3, b: &V3) -> V3 {
    [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]
}

/// a row dot product as np.einsum("ij,ij->i") computes it: (x0 + x2) + x1 (measured on NumPy 2.5; the
/// plain left-to-right sum differs in the last bit for about one row in seven)
#[inline(always)]
pub fn dot(a: &V3, b: &V3) -> f64 {
    (a[0] * b[0] + a[2] * b[2]) + a[1] * b[1]
}

#[inline(always)]
pub fn norm(a: &V3) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

/// kinesim.seg_tri (eps = 1e-9)
#[inline(always)]
fn seg_tri(p0: &V3, p1: &V3, t: &[V3; 3]) -> bool {
    let eps = 1e-9;
    let d = sub(p1, p0);
    let e1 = sub(&t[1], &t[0]);
    let e2 = sub(&t[2], &t[0]);
    let p = cross(&d, &e2);
    let det = dot(&e1, &p);
    if !(det.abs() > 1e-14) {
        return false;
    }
    let inv = 1.0 / det;
    let s = sub(p0, &t[0]);
    let u = dot(&s, &p) * inv;
    let q = cross(&s, &e1);
    let v = dot(&d, &q) * inv;
    let tt = dot(&e2, &q) * inv;
    u >= -eps && v >= -eps && u + v <= 1.0 + eps && tt >= 0.0 && tt <= 1.0
}

/// kinesim.tri_tri for one pair
#[inline]
pub fn tri_tri(a: &[V3; 3], b: &[V3; 3]) -> bool {
    for (x, y) in [(a, b), (b, a)] {
        for (i, j) in [(0usize, 1usize), (1, 2), (2, 0)] {
            if seg_tri(&x[i], &x[j], y) {
                return true;
            }
        }
    }
    false
}

/// simulate.penetrating for one pair
#[inline]
pub fn penetrating(ta: &[V3; 3], tb: &[V3; 3], tol: f64) -> bool {
    for (x, y) in [(ta, tb), (tb, ta)] {
        let e1 = sub(&y[1], &y[0]);
        let e2 = sub(&y[2], &y[0]);
        let n = cross(&e1, &e2);
        let area2 = norm(&n);
        let l0 = norm(&sub(&y[1], &y[0]));
        let l1 = norm(&sub(&y[2], &y[1]));
        let l2 = norm(&sub(&y[0], &y[2]));
        let edge_len = l0.max(l1).max(l2);
        let height = area2 / edge_len.max(1e-12);
        for (i, j) in [(0usize, 1usize), (1, 2), (2, 0)] {
            let p0 = &x[i];
            let d = sub(&x[j], &x[i]);
            let p = cross(&d, &e2);
            let det = dot(&e1, &p);
            if !(det.abs() > 1e-14) {
                continue;
            }
            let inv = 1.0 / det;
            let s = sub(p0, &y[0]);
            let u = dot(&s, &p) * inv;
            let q = cross(&s, &e1);
            let v = dot(&d, &q) * inv;
            let tt = dot(&e2, &q) * inv;
            let w = 1.0 - u - v;
            let hit = u >= 0.0 && v >= 0.0 && w >= 0.0 && tt >= 0.0 && tt <= 1.0;
            if !hit {
                continue;
            }
            let inner = u.min(v).min(w) * height > tol;
            let seg = norm(&d);
            let mid = tt.min(1.0 - tt) * seg > tol;
            let transversal = dot(&d, &n).abs() > 0.02 * seg * area2;
            if inner && mid && transversal {
                return true;
            }
        }
    }
    false
}

/// simulate.crossing_depth for one pair
#[inline]
pub fn crossing_depth(ta: &[V3; 3], tb: &[V3; 3]) -> f64 {
    fn ext(t: &[V3; 3], u: &[V3; 3]) -> f64 {
        let mut n = cross(&sub(&u[1], &u[0]), &sub(&u[2], &u[0]));
        let l = norm(&n).max(1e-12);
        n = [n[0] / l, n[1] / l, n[2] / l];
        let s0 = dot(&sub(&t[0], &u[0]), &n);
        let s1 = dot(&sub(&t[1], &u[0]), &n);
        let s2 = dot(&sub(&t[2], &u[0]), &n);
        let mx = s0.max(s1).max(s2);
        let mn = s0.min(s1).min(s2);
        mx.min(-mn)
    }
    ext(ta, tb).min(ext(tb, ta))
}

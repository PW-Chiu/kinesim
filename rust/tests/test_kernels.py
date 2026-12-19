"""Rust kernels against the NumPy originals: every answer must be identical (bit for bit for numbers).

    python rust/tests/test_kernels.py [model_job_dir ...]

Random triangles, near-degenerate ones, grazing / coplanar pairs, and (optionally) real triangle pairs taken
from the meshes of analysed jobs."""
import os
import sys
import time
import pickle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))

import ks_core                                 # noqa: E402
import native                                  # noqa: E402
native.core = None          # the Python functions below stay pure NumPy: they are the reference
from kinesim import tri_tri                    # noqa: E402
from simulate import penetrating, crossing_depth   # noqa: E402


def cases(rng, n):
    """pairs of triangles that are likely to meet, with many borderline configurations"""
    out = []
    # 1 random overlapping soup
    A = rng.random((n, 1, 3)) * 50 + (rng.random((n, 3, 3)) - 0.5) * 20
    B = A[:, :1] + (rng.random((n, 3, 3)) - 0.5) * 20
    out.append((A, B))
    # 2 coplanar / touching: B is A moved inside its own plane, or a shared edge
    A = rng.random((n, 3, 3)) * 30
    e1, e2 = A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]
    k = rng.random((n, 2, 1))
    B = A + (k[:, :1] * e1[:, None] + k[:, 1:] * e2[:, None]) * 0.3
    out.append((A, B))
    Bs = A.copy()
    Bs[:, 2] = A[:, 0] + A[:, 1] - A[:, 2]           # shares edge 0-1, folded flat
    out.append((A, Bs))
    # 3 grid-aligned, integer and 0.5 coordinates (exact zeros of determinants, edges through vertices)
    A = np.round(rng.random((n, 3, 3)) * 8) / 2
    B = np.round(rng.random((n, 3, 3)) * 8) / 2
    out.append((A, B))
    # 4 near-degenerate (slivers, zero area, repeated vertices)
    A = rng.random((n, 3, 3)) * 10
    A[::3, 2] = A[::3, 1] + 1e-13
    A[1::3, 2] = (A[1::3, 0] + A[1::3, 1]) / 2
    B = rng.random((n, 3, 3)) * 10
    B[::5, 1] = B[::5, 0]
    out.append((A, B))
    # 5 big coordinates (plant layout in mm, far from the origin)
    A = 1e5 + rng.random((n, 1, 3)) * 100 + (rng.random((n, 3, 3)) - 0.5) * 30
    B = A[:, :1] + (rng.random((n, 3, 3)) - 0.5) * 30
    out.append((A, B))
    # 6 just touching within 0.05 mm (penetrating tolerance)
    A = rng.random((n, 3, 3)) * 20
    nrm = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    c = A.mean(1)
    B = c[:, None] + (rng.random((n, 3, 3)) - 0.5) * 20
    B[:, 0] = c + nrm * rng.choice([0.0, 0.03, 0.05, 0.07, -0.05], n)[:, None]
    out.append((A, B))
    return out


def real_pairs(job, n, rng):
    M = pickle.load(open(os.path.join(job, "meshes.pkl"), "rb"))
    Ts = []
    items = M.values() if isinstance(M, dict) else M
    for v in items:
        try:
            V, F = v[0], v[1]
            Ts.append(np.asarray(V, float)[np.asarray(F)])
        except Exception:
            continue
        if sum(len(t) for t in Ts) > 4 * n:
            break
    T = np.concatenate(Ts)
    i = rng.integers(0, len(T), n)
    # the same part against itself shifted a little: many meeting pairs, many grazing ones
    j = np.clip(i + rng.integers(-3, 4, n), 0, len(T) - 1)
    B = T[j] + rng.choice([0.0, 0.01, 0.3], (n, 1, 1)) * rng.standard_normal((n, 1, 3))
    return T[i], B


def check(name, A, B):
    A = np.ascontiguousarray(A, float)
    B = np.ascontiguousarray(B, float)
    bad = 0
    t = time.time()
    r0 = tri_tri(A, B)
    t_py = time.time() - t
    t = time.time()
    r1 = ks_core.tri_tri(A, B)
    t_rs = time.time() - t
    bad += int((r0 != r1).sum())
    idx_a = np.arange(len(A))[::-1].copy()
    r1i = ks_core.tri_tri_idx(A[::-1].copy(), B, idx_a, np.arange(len(B)))
    bad += int((r0 != r1i).sum())
    p0 = penetrating(A, B)
    p1 = ks_core.penetrating(A, B)
    bad += int((p0 != p1).sum())
    p1i = ks_core.penetrating_idx(A, B, np.arange(len(A)), np.arange(len(B)), 0.05)
    bad += int((p0 != p1i).sum())
    d0 = crossing_depth(A, B)
    d1 = ks_core.crossing_depth(A, B)
    same = (d0 == d1) | (np.isnan(d0) & np.isnan(d1))
    bad += int((~same).sum())
    print(f"  {name:28s} n={len(A):8d} hits={int(r0.sum()):7d} pen={int(p0.sum()):7d}  "
          f"mismatch={bad}  tri_tri {t_py * 1e3:7.1f} ms -> {t_rs * 1e3:6.1f} ms")
    return bad


if __name__ == "__main__":
    rng = np.random.default_rng(7)
    bad = 0
    for k, (A, B) in enumerate(cases(rng, 400_000)):
        bad += check(f"synthetic {k}", A, B)
    for job in sys.argv[1:]:
        A, B = real_pairs(job, 400_000, rng)
        bad += check("real " + os.path.basename(job.rstrip("/\\")), A, B)
    print("ALL SAME" if bad == 0 else f"MISMATCHES: {bad}")
    sys.exit(1 if bad else 0)

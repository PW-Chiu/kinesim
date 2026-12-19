"""Rust subdivide / bounds against mechanism.subdivide and T.min(1) / T.max(1): identical arrays."""
import os
import sys
import time
import pickle
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("KS_DEV"):
    sys.path.insert(0, os.environ["KS_DEV"])
sys.path.insert(1, os.path.dirname(os.path.dirname(HERE)))

import ks_core                                     # noqa: E402
import native                                  # noqa: E402
native.core = None          # the Python functions below stay pure NumPy: they are the reference
import mechanism                                   # noqa: E402


def py_subdivide(T, emax, *labels):
    return mechanism.subdivide.__wrapped__(T, emax, *labels) if hasattr(mechanism.subdivide, "__wrapped__") \
        else mechanism.subdivide(T, emax, *labels)


def check(name, T, emax=30.0):
    bad = 0
    I = np.arange(len(T)) * 3
    F = (np.arange(len(T)) % 17).astype(np.int64)
    t = time.time()
    r0 = py_subdivide(T, emax, I, F)
    tp = time.time() - t
    t = time.time()
    r1 = ks_core.subdivide(np.ascontiguousarray(T, float), emax)
    tr = time.time() - t
    if r1 is None:
        same = r0[0] is T
    else:
        T2, src = r1
        same = np.array_equal(r0[0], T2) and np.array_equal(r0[1], I[src]) and np.array_equal(r0[2], F[src])
        same &= r0[1].dtype == I[src].dtype
    bad += not same
    mn, mx = ks_core.bounds(np.ascontiguousarray(T, float))
    sb = np.array_equal(mn, T.min(1)) and np.array_equal(mx, T.max(1)) if len(T) else True
    bad += not sb
    print(f"  {name:22s} n={len(T):8d} -> {len(r0[0]):9d}  subdivide {'same' if same else 'DIFFERENT'}  "
          f"bounds {'same' if sb else 'DIFFERENT'}  {tp * 1e3:7.1f} ms -> {tr * 1e3:6.1f} ms")
    return bad


if __name__ == "__main__":
    rng = np.random.default_rng(3)
    bad = 0
    bad += check("small (no split)", rng.random((50000, 3, 3)) * 20)
    bad += check("mixed", rng.random((50000, 1, 3)) * 1000 + (rng.random((50000, 3, 3)) - 0.5) * rng.choice([5, 40, 90, 300], (50000, 1, 1)))
    bad += check("long slivers", np.stack([np.zeros((20000, 3)), rng.random((20000, 3)) * 700, rng.random((20000, 3)) * 2], 1))
    bad += check("exact multiples", np.round(rng.random((20000, 3, 3)) * 4) * 30.0)
    bad += check("far away", 1e5 + rng.random((30000, 3, 3)) * 200)
    bad += check("empty", np.zeros((0, 3, 3)))
    for job in sys.argv[1:]:
        M = pickle.load(open(os.path.join(job, "meshes.pkl"), "rb"))
        Ts = [np.asarray(v[0], float)[np.asarray(v[1])] for v in (M.values() if isinstance(M, dict) else M)]
        T = np.concatenate(Ts)
        bad += check("real " + os.path.basename(job.rstrip("/\\")), T)
    print("ALL SAME" if bad == 0 else f"DIFFERENT: {bad}")
    sys.exit(1 if bad else 0)

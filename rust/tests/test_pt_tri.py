"""analyze_layout._pt_tri (smallest point-triangle distance) in Rust against NumPy: the same number.
Random cases (degenerate triangles, points on faces and edges, caps), then (with a job folder) every call
made while recognising the mechanisms of a real model."""
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("KS_DEV"):
    sys.path.insert(0, os.environ["KS_DEV"])
sys.path.insert(1, os.path.join(HERE, "..", ".."))

import native                 # noqa: E402
import analyze_layout as al   # noqa: E402

stats = {"calls": 0, "bad": 0, "t_py": 0.0, "t_rs": 0.0}


def check(P, T, cap=np.inf):
    t = time.perf_counter()
    a = al._pt_tri_np(P, T, cap)
    stats["t_py"] += time.perf_counter() - t
    t = time.perf_counter()
    b = native.core.pt_tri(P, T, float(cap))
    stats["t_rs"] += time.perf_counter() - t
    stats["calls"] += 1
    if not (a == b or (np.isnan(a) and np.isnan(b))):
        stats["bad"] += 1
        if stats["bad"] <= 5:
            print("  DIFFERENT", P.shape, T.shape, cap, repr(a), repr(b))
    return a


if __name__ == "__main__":
    if native.core is None:
        sys.exit("ks_core not loaded: " + native.why)
    rng = np.random.default_rng(13)
    for i in range(3000):
        n, m = int(rng.choice([1, 3, 150])), int(rng.choice([1, 2, 40, 1500]))
        T = rng.random((m, 3, 3)) * 20
        if i % 4 == 0:
            T[:, 2] = T[:, 0] + rng.random((m, 1)) * (T[:, 1] - T[:, 0])        # degenerate (collinear)
        if i % 9 == 0:
            T[: m // 2, 1] = T[: m // 2, 0]                                     # zero-length edges
        P = rng.random((n, 3)) * 20
        if i % 3 == 0:                                                          # points on faces / edges
            k = rng.integers(0, m, n)
            w = rng.dirichlet([1, 1, 1], n)
            w[: n // 2, 2] = 0
            P = np.einsum("nk,nkc->nc", w, T[k])
        if i % 5 == 0:
            T, P = np.round(T, 1), np.round(P, 1)
        cap = (np.inf, 4.0, 0.5, 30.0)[i % 4]
        check(P, T, cap)
    print(f"random: {stats['calls']} calls, {stats['bad']} different, NumPy {stats['t_py']:.1f}s, Rust {stats['t_rs']:.2f}s")
    if len(sys.argv) > 1:
        import assess
        rnd_bad = stats["bad"]
        stats.update(calls=0, bad=rnd_bad, t_py=0.0, t_rs=0.0)
        al.pt_tri = check
        os.environ["KINESIM_GPU"] = "0"
        assess.assess(sys.argv[1], log=lambda *a: None, only={-999}, workers=1)
        print(f"real: {stats['calls']} calls, {stats['bad'] - rnd_bad} different; "
              f"NumPy {stats['t_py']:.1f}s, Rust {stats['t_rs']:.2f}s")
    print("ALL SAME" if not stats["bad"] else "DIFFERENT")
    sys.exit(1 if stats["bad"] else 0)

"""lineflow.Route.project in Rust against the NumPy version: identical (s, d, h)."""
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("KS_DEV"):
    sys.path.insert(0, os.environ["KS_DEV"])
sys.path.insert(1, os.path.join(HERE, "..", ".."))

import native          # noqa: E402
import lineflow        # noqa: E402


def route(rng, kind):
    if kind == "straight":
        pts = np.array([[0.0, 0.0], [4000.0, 0.0]])
    elif kind == "L":
        pts = np.array([[0.0, 0.0], [2500.0, 0.0], [2500.0, 1800.0]])
    elif kind == "zigzag":
        pts = np.cumsum(rng.random((12, 2)) * [600, 400] - [0, 200], axis=0)
    else:                                   # a curve made of many short pieces (a turntable rim)
        a = np.linspace(0, np.pi, 90)
        pts = np.c_[800 * np.cos(a), 800 * np.sin(a)] + 1000
    q = rng.standard_normal(4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    o = rng.random(3) * 5000
    return lineflow.Route(pts, R[0], R[1], R[2], o, 812.5), R, o


if __name__ == "__main__":
    rng = np.random.default_rng(21)
    bad = 0
    for rep in range(3):
     for kind in ("straight", "L", "zigzag", "arc"):
        for n in (1, 2, 3, 50, 4001, 30000, 250000):
            Rt, R, o = route(rng, kind)
            lo, hi = Rt.q.min(0) - 300, Rt.q.max(0) + 300
            P2 = lo + rng.random((n, 2)) * (hi - lo)
            if n > 50:
                P2[::7] = Rt.q[rng.integers(0, len(Rt.q), len(P2[::7]))]   # exactly on route corners
            X = o + P2[:, :1] * R[0] + P2[:, 1:] * R[1] + (rng.random((n, 1)) * 600 + 700) * R[2]
            native.core = None
            t = time.time()
            ref = Rt.project(X)
            tp = time.time() - t
            native.load()
            t = time.time()
            got = Rt.project(X)
            tr = time.time() - t
            same = all(np.array_equal(a, b) for a, b in zip(ref, got))
            bad += not same
            print(f"  {kind:8s} n={n:7d} {'same' if same else 'DIFFERENT'}  {tp * 1e3:8.1f} ms -> {tr * 1e3:6.1f} ms")
    print("ALL SAME" if not bad else f"DIFFERENT: {bad}")
    sys.exit(1 if bad else 0)

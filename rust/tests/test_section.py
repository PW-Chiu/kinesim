"""cams.section in Rust against the Python loop: identical segments and faces.
Random meshes (with vertices exactly on the plane), then (with a job folder) every call made while
recognising the mechanisms of a real model."""
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("KS_DEV"):
    sys.path.insert(0, os.environ["KS_DEV"])
sys.path.insert(1, os.path.join(HERE, "..", ".."))

import native          # noqa: E402
import cams            # noqa: E402

stats = {"calls": 0, "bad": 0, "tris": 0, "t_py": 0.0, "t_rs": 0.0}


def check(T, tf, s):
    t = time.perf_counter()
    a = cams._section_loop(T, tf, s)
    stats["t_py"] += time.perf_counter() - t
    t = time.perf_counter()
    b = cams._section_rs(native.core, T, tf, s)
    stats["t_rs"] += time.perf_counter() - t
    ok = all(np.array_equal(x, y, equal_nan=x.dtype.kind == "f") and x.shape == y.shape and x.dtype == y.dtype for x, y in zip(a, b))
    stats["calls"] += 1
    stats["tris"] += len(T)
    if not ok:
        stats["bad"] += 1
        if stats["bad"] <= 3:
            print("  DIFFERENT", len(T), a[0].shape, b[0].shape)
    return a


if __name__ == "__main__":
    if native.core is None:
        sys.exit("ks_core not loaded: " + native.why)
    rng = np.random.default_rng(8)
    for i in range(400):
        n = int(rng.choice([0, 1, 5, 300, 20000]))
        T = rng.random((n, 3, 3)) * 100
        if i % 3 == 0:
            T = np.round(T)                                     # vertices exactly on the plane z = 50
        o = np.array([0.0, 0.0, 50.0]) if i % 2 else rng.random(3) * 100
        d = np.array([0.0, 0.0, 1.0]) if i % 2 else rng.standard_normal(3)
        d = d / np.linalg.norm(d)
        s = (T - o) @ d
        if i % 5 == 0 and n:
            s[rng.random(s.shape) < 0.2] = 0.0
        if i % 11 == 0 and n:
            s[rng.random(s.shape) < 0.05] = np.nan
        tf = rng.integers(0, 50, n)
        check(T, tf, s)
    print(f"random: {stats['calls']} calls, {stats['bad']} different")
    if len(sys.argv) > 1:                       # every call of a real recognition run (a copy of a job)
        import assess
        ref_section = cams.section

        def hook(L, x, o, d):
            T = L.world_tris(x)
            tf = L.tri_face[L.inst[x][2]]
            return check(T, tf, (T - o) @ d)
        cams.section = hook
        rnd_bad = stats["bad"]
        for k in ("calls", "bad", "tris"):
            stats[k] = 0
        stats["t_py"] = stats["t_rs"] = 0.0
        stats["bad"] = rnd_bad
        os.environ["KINESIM_GPU"] = "0"
        assess.assess(sys.argv[1], log=lambda *a: None, only={-999}, workers=1)
        print(f"real: {stats['calls']} calls ({stats['tris']} triangles), {stats['bad']} different; "
              f"Python loop {stats['t_py']:.1f}s, Rust {stats['t_rs']:.1f}s")
    print("ALL SAME" if not stats["bad"] else "DIFFERENT")
    sys.exit(1 if stats["bad"] else 0)

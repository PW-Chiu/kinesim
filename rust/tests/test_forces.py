"""dynamics.forces_numpy in Rust (ks_core.forces) against the NumPy version: the same force, torque, sum
of normal forces and the same updates of the `ignore` array, to the last bit.
Random cases, then (with a job folder) every call of a real work-cycle simulation."""
import os
import sys
import time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if os.environ.get("KS_DEV"):
    sys.path.insert(0, os.environ["KS_DEV"])
sys.path.insert(1, os.path.join(HERE, "..", ".."))

import native          # noqa: E402
import dynamics        # noqa: E402

REF = dynamics.forces_numpy
stats = {"calls": 0, "bad": 0, "t_py": 0.0, "t_rs": 0.0, "pts": 0}


def same(a, b):
    return all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, b))


def check(P, AX, ig, idx, par):
    ig1 = None if ig is None else ig.copy()
    ig2 = None if ig is None else ig.copy()
    t = time.perf_counter()
    a = REF(P, AX, ig1, idx, par)
    stats["t_py"] += time.perf_counter() - t
    t = time.perf_counter()
    b = native.core.forces(P, AX, ig2, idx, par)
    stats["t_rs"] += time.perf_counter() - t
    ok = same(a, b) and (ig is None or np.array_equal(ig1, ig2))
    stats["calls"] += 1
    stats["pts"] += len(idx)
    if not ok:
        stats["bad"] += 1
        if stats["bad"] <= 5:
            print("  DIFFERENT", len(idx), a, b)
    return a, ig1


def rot(rng):
    q = rng.standard_normal(4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def random_cases(rng, n_cases=3000):
    prm = dict(k=2e5, c=300.0, kt=50.0, mu=0.5, mu_roll=0.02)
    for i in range(n_cases):
        N = int(rng.choice([1, 2, 3, 10, 200, 5000]))
        P = rng.random((N, 3)) * 0.4 - 0.2
        if i % 5 == 0:                                   # points exactly on the axis, the top, the side
            P[:N // 3] = np.round(P[:N // 3], 2)
        AX = np.zeros((N, 3))
        AX[rng.random(N) < 0.3] = rot(rng)[0]
        ig = None if i % 3 == 0 else np.maximum(rng.random(N) * 0.004 - 0.002, 0.0)
        m = int(rng.integers(0, N + 1))
        idx = rng.choice(N, m, replace=False).astype(np.int64)
        Rg, Rn, Q = rot(rng), rot(rng), rot(rng) if i % 4 else np.eye(3)
        tg = rng.random(3) * 0.01
        tn = tg + rng.random(3) * 1e-4
        c = rng.random(3) * 0.02
        par = dynamics.pack_par(Rg, tg, Rn, tn, c, Q, rng.standard_normal(3) * 0.1, rng.standard_normal(3),
                                0.06 + rng.random() * 0.1, 0.1 + rng.random() * 0.2, prm, 0.002, i % 7 == 0)
        check(P, AX, ig, idx, par)


if __name__ == "__main__":
    if native.core is None:
        sys.exit("ks_core not loaded: " + native.why)
    random_cases(np.random.default_rng(5))
    print(f"random: {stats['calls']} calls, {stats['bad']} different")
    if len(sys.argv) > 1:                                # every call of real work cycles
        wd, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1
        rnd_bad = stats["bad"]
        for k in stats:
            stats[k] = 0 if k != "t_py" and k != "t_rs" else 0.0
        stats["bad"] = rnd_bad

        def hook(P, AX, ig, idx, par):
            a, ig1 = check(P, AX, ig, idx, par)
            if ig is not None:
                ig[:] = ig1
            return a
        dynamics.forces_cpu = hook          # every call of the simulation loop
        ctx = dynamics._load(wd)
        for k in range(n):
            dynamics._one(ctx, k, None, lambda *a: None)
            print(f"  station {k}: {stats['calls']} calls so far, {stats['bad']} different")
        print(f"real: {stats['calls']} calls ({stats['pts']} points), {stats['bad']} different; "
              f"NumPy {stats['t_py']:.1f}s, Rust {stats['t_rs']:.1f}s")
    print("ALL SAME" if not stats["bad"] else "DIFFERENT")
    sys.exit(1 if stats["bad"] else 0)

"""The Rust core (ks_core.pyd, built from rust/ks_core): the inner loops of the interference sweeps.

Each Rust function gives exactly the answer of the NumPy code it replaces.  On loading, a self-test runs
both on a few thousand awkward triangle pairs; if anything differs (another NumPy build summing in another
order, a broken build) the module is not used and everything stays in Python.

    KINESIM_NATIVE=0      always use the Python code
"""
import os
import time
import numpy as np

core = None              # the ks_core module when it is in use
why = ""                 # why it is not


def _self_test(ks):
    from kinesim import tri_tri
    from simulate import penetrating, crossing_depth
    rng = np.random.default_rng(11)
    n = 4000
    A = rng.random((n, 1, 3)) * 40 + (rng.random((n, 3, 3)) - 0.5) * 20
    B = A[:, :1] + (rng.random((n, 3, 3)) - 0.5) * 20
    C = np.round(rng.random((n, 3, 3)) * 8) / 2                      # grid points: exact zeros
    D = np.round(rng.random((n, 3, 3)) * 8) / 2
    E = rng.random((n, 3, 3)) * 30                                     # coplanar, overlapping
    k = rng.random((n, 2, 1))
    F = E + (k[:, :1] * (E[:, 1] - E[:, 0])[:, None] + k[:, 1:] * (E[:, 2] - E[:, 0])[:, None]) * 0.3
    for X, Y in ((A, B), (C, D), (E, F)):
        if not np.array_equal(tri_tri(X, Y), ks.tri_tri(X, Y)):
            return False
        if not np.array_equal(penetrating(X, Y), ks.penetrating(X, Y)):
            return False
        d0, d1 = crossing_depth(X, Y), ks.crossing_depth(X, Y)
        if not np.array_equal(d0, d1, equal_nan=True):
            return False
        mn, mx = ks.bounds(X)
        if not (np.array_equal(mn, X.min(1)) and np.array_equal(mx, X.max(1))):
            return False
    # subdivision and the grid table against the Python formulas
    import mechanism
    T = rng.random((3000, 1, 3)) * 400 + (rng.random((3000, 3, 3)) - 0.5) * rng.choice([5, 70, 200], (3000, 1, 1))
    e = np.linalg.norm(T[:, [1, 2, 0]] - T, axis=2).max(1)
    nk = np.maximum(1, np.ceil(e / 30.0 - 1e-9)).astype(np.int64)
    ref = [T[nk == 1]]
    for k_ in np.unique(nk[nk > 1]):
        ref.append(np.einsum("mvw,iwc->imvc", mechanism._template(int(k_)), T[nk == k_]).reshape(-1, 3, 3))
    got = ks.subdivide(T, 30.0)
    if got is None or not np.array_equal(got[0], np.concatenate(ref)):
        return False
    sel = np.arange(len(T))
    i_, k_ = mechanism._cells(T, 30.0)
    o_ = np.argsort(k_, kind="stable")
    u_, st_, c_ = np.unique(k_[o_], return_index=True, return_counts=True)
    g = ks.grid_table(T, sel, 30.0)
    if not all(np.array_equal(x, y) for x, y in zip(g, (sel[i_][o_], u_, st_, c_))):
        return False
    return True


def _fma_ok(ks):
    """the rigid transform adds its products like NumPy's matmul on this machine (needs hardware FMA)"""
    try:
        if not ks.hardware_fma():
            return False
        rng = np.random.default_rng(12)
        q = rng.standard_normal(4)
        q /= np.linalg.norm(q)
        w, x, y, z = q
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
        t = rng.random(3) * 300
        for n in (2, 7, 500, 20000):
            T = rng.random((n, 3, 3)) * 2000 - 1000
            if not np.array_equal(ks.transform(T, R, t), T @ R.T + t):
                return False
            V = T.reshape(-1, 3)
            if not np.array_equal(ks.transform(V, R, None), V @ R.T):
                return False
        return True
    except Exception:
        return False


def load():
    global core, why
    if os.environ.get("KINESIM_NATIVE", "1") == "0":
        core, why = None, "KINESIM_NATIVE=0"
        return None
    try:
        import ks_core
    except Exception as e:
        core, why = None, f"{type(e).__name__}: {str(e)[:120]}"
        return None
    try:
        ok = _self_test(ks_core)
    except Exception as e:
        core, why = None, f"self-test failed: {type(e).__name__}: {str(e)[:120]}"
        return None
    if not ok:
        core, why = None, "self-test: results differ from NumPy"
        return None
    ks_core._fma = _fma_ok(ks_core)      # without it, rigid transforms stay in NumPy
    core, why = ks_core, ""
    share_threads(force=True)
    return core


_run_dir = [None]       # a sweep worker: the folder of busy-worker heartbeat files (parallel.py)
_last = [0.0]


def share_threads(run_dir=None, force=False):
    """Threads for the Rust loops of this process.  A pool worker takes its share of the cores among the
    workers that are busy right now (the heartbeat files in run_dir), so the last long sweep of a run gets
    the whole machine; a run without a pool (one sweep, the bench) gets all cores.  Re-checked at most
    once a second.  The results never depend on it: every parallel loop keeps the sequential order."""
    if core is None or not hasattr(core, "set_threads"):
        return
    if run_dir is not None:
        _run_dir[0] = run_dir
    now = time.monotonic()
    if not force and now - _last[0] < 1.0:
        return
    _last[0] = now
    cpus = os.cpu_count() or 1
    n = cpus
    if _run_dir[0] is not None:
        try:
            n = max(1, cpus // max(1, len(os.listdir(_run_dir[0]))))
        except OSError:
            n = 1
    if os.environ.get("KINESIM_THREADS"):
        n = max(1, int(os.environ["KINESIM_THREADS"]))
    core.set_threads(n)


def share_among(n_workers):
    """threads for one of n_workers pool processes that run side by side (the stations of the work-cycle
    simulation): an equal share of the cores"""
    if core is None or not hasattr(core, "set_threads"):
        return
    n = max(1, (os.cpu_count() or 1) // max(1, int(n_workers)))
    if os.environ.get("KINESIM_THREADS"):
        n = max(1, int(os.environ["KINESIM_THREADS"]))
    core.set_threads(n)


def use(on):
    """switch at run time (tests compare both paths in one process)"""
    global core
    if on:
        return load()
    core = None
    return None


load()

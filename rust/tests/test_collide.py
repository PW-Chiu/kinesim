"""mechanism.collide_grid with the Rust candidate loop against the Python one.

Both paths must return the same pairs AND call the exclusion / acceptance filters with the same chunks in
the same order (the early exit first=True depends on where a chunk ends)."""
import os
import sys
import time
import hashlib
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
os.environ.setdefault("KINESIM_GPU", "0")

import native                                         # noqa: E402
import mechanism                                      # noqa: E402
from mechanism import collide_grid, StaticSet, subdivide    # noqa: E402
from simulate import penetrating                      # noqa: E402


def soup(rng, n, size, span, off=0.0):
    c = rng.random((n, 1, 3)) * span + off
    return c + (rng.random((n, 3, 3)) - 0.5) * size


def scenes(rng):
    S = []
    # plain soups, several densities
    S.append(("loose", soup(rng, 20000, 25, [500, 500, 80]), soup(rng, 60000, 25, [500, 500, 80])))
    S.append(("dense", soup(rng, 30000, 6, [120, 120, 40]), soup(rng, 80000, 6, [120, 120, 40])))
    # crowded cells -> recursive refinement (tiny triangles packed in a few 30 mm cells)
    S.append(("crowded", soup(rng, 20000, 1.5, [40, 40, 40]), soup(rng, 30000, 1.5, [40, 40, 40])))
    # long thin triangles (a 350 mm rod) against fine ones -> direct pairing at depth > 0
    rod = np.zeros((400, 3, 3))
    z = np.linspace(0, 350, 401)
    ang = rng.random(400) * 2 * np.pi
    rod[:, 0] = np.c_[10 * np.cos(ang), 10 * np.sin(ang), z[:-1]]
    rod[:, 1] = np.c_[10 * np.cos(ang + 0.1), 10 * np.sin(ang + 0.1), z[:-1]]
    rod[:, 2] = np.c_[10 * np.cos(ang), 10 * np.sin(ang), z[1:] + 300]
    fine = soup(rng, 40000, 2, [30, 30, 400], off=-15)
    S.append(("rod", np.concatenate([rod, soup(rng, 3000, 3, [30, 30, 30])]), fine))
    # far from the origin (plant coordinates), big
    S.append(("far", soup(rng, 50000, 20, [2000, 800, 300], off=5e4), soup(rng, 150000, 20, [2000, 800, 300], off=5e4)))
    # coplanar touching faces (a plate resting on a plate)
    P = rng.random((20000, 1, 3)) * [300, 300, 0] + (rng.random((20000, 3, 3)) - 0.5) * [12, 12, 0]
    Q = rng.random((20000, 1, 3)) * [300, 300, 0] + (rng.random((20000, 3, 3)) - 0.5) * [12, 12, 0]
    Q[:, :, 2] += rng.choice([0.0, 1e-9, 0.04], (20000, 1))
    S.append(("coplanar", P, Q))
    # subdivided real-looking boxes (meshlib)
    import meshlib
    V, F = meshlib.box(np.zeros(3), np.array([200.0, 100, 50]))
    Bx = subdivide(V[F], 30.0)[0]
    V2, F2 = meshlib.box(np.array([190.0, 20, 10]), np.array([300.0, 80, 70]))
    S.append(("boxes", subdivide(V2[F2], 30.0)[0], Bx))
    return S


class Rec:
    """filters that record what they were called with"""
    def __init__(self, A, B, rng_seed):
        self.A, self.B = A, B
        self.log = []
        self.seed = rng_seed

    def excl(self, a, b):
        self.log.append(("e", hashlib.sha1(np.asarray(a, np.int64).tobytes() + np.asarray(b, np.int64).tobytes()).hexdigest()))
        # a deterministic rule that drops some pairs
        return ((a * 7 + b * 13 + self.seed) % 5) == 0

    def accept(self, a, b):
        self.log.append(("c", hashlib.sha1(np.asarray(a, np.int64).tobytes() + np.asarray(b, np.int64).tobytes()).hexdigest()))
        return penetrating(self.A[a], self.B[b])


def run(A, B, stat, first, filt, nat):
    native.use(nat)
    Bin = StaticSet(B) if stat else B
    r = Rec(A, B, 3) if filt else None
    t = time.time()
    a, b = collide_grid(A, Bin, first=first, excl=r.excl if r else None, accept=r.accept if r else None)
    dt = time.time() - t
    return a, b, (r.log if r else []), dt


if __name__ == "__main__":
    rng = np.random.default_rng(5)
    bad = 0
    tp = tr = 0.0
    for name, A, B in scenes(rng):
        for stat in (False, True):
            for first in (False, True):
                for filt in (False, True):
                    a0, b0, l0, t0 = run(A, B, stat, first, filt, False)
                    a1, b1, l1, t1 = run(A, B, stat, first, filt, True)
                    same = np.array_equal(a0, a1) and np.array_equal(b0, b1) and l0 == l1
                    bad += not same
                    tp += t0
                    tr += t1
                    print(f"  {name:9s} static={int(stat)} first={int(first)} filters={int(filt)}  pairs={len(a0):7d} "
                          f"calls={len(l0):4d}  {'same' if same else 'DIFFERENT'}  {t0 * 1e3:8.1f} ms -> {t1 * 1e3:7.1f} ms")
    # many small chunks: more than 2M candidates in one query (chunk boundaries of the early exit)
    A = soup(rng, 60000, 30, [300, 300, 60])
    B = soup(rng, 60000, 30, [300, 300, 60])
    for first in (False, True):
        a0, b0, l0, t0 = run(A, B, True, first, True, False)
        a1, b1, l1, t1 = run(A, B, True, first, True, True)
        same = np.array_equal(a0, a1) and np.array_equal(b0, b1) and l0 == l1
        bad += not same
        print(f"  big-chunks first={int(first)} pairs={len(a0)} calls={len(l0)} {'same' if same else 'DIFFERENT'} "
              f"{t0 * 1e3:.0f} ms -> {t1 * 1e3:.0f} ms")
    print(f"total python {tp:.2f}s rust {tr:.2f}s")
    print("ALL SAME" if bad == 0 else f"DIFFERENT: {bad}")
    sys.exit(1 if bad else 0)

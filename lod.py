"""Light versions of a mesh for showing it on weak computers (showcase.py).

simplify(V, F, fid, tols): edge collapse with quadric errors (Garland-Heckbert), many independent edges at a
time so it runs in numpy.  One pass over growing tolerances; returns the mesh at each of them.  The error is a
distance in mm: flat and gently curved areas lose most of their triangles, edges and outlines stay.
corners(V, F, fid): vertices split where the surface has an edge, so the page can work out the normals itself."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def weld(V, F, fid, eps):
    _, first, inv = np.unique(np.round(V / eps).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    F = inv.ravel()[F]
    ok = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
    return V[first], F[ok], fid[ok]


def _edges(F, n):
    e = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    k, cnt = np.unique(e[:, 0] * n + e[:, 1], return_counts=True)
    return np.c_[k // n, k % n], cnt


def _vmin(idx, val, n):
    out = np.full(n, np.inf)
    np.minimum.at(out, idx, val)
    return out


def simplify(V, F, fid, tols, seed=0):
    rng = np.random.default_rng(seed)
    diag = float(np.linalg.norm(np.ptp(V, axis=0))) or 1.0
    V, F, fid = weld(np.asarray(V, float), np.asarray(F, np.int64), np.asarray(fid), diag * 1e-6)
    out = []
    if not len(F):
        return [(V, F, fid)] * len(tols)
    n = len(V)
    c0 = V.mean(0)
    V = V - c0
    T = V[F]
    nr = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    a2 = np.linalg.norm(nr, axis=1)
    nr /= np.maximum(a2, 1e-30)[:, None]
    # quadric (10 numbers) + weight per vertex
    def quad(nm, p, w):
        d = -np.einsum("ij,ij->i", nm, p)
        h = np.c_[nm, d]
        i, j = np.triu_indices(4)
        return h[:, i] * h[:, j] * w[:, None]
    Q = np.zeros((n, 10))
    W = np.zeros(n)
    q = quad(nr, T[:, 0], a2)
    for k in range(3):
        np.add.at(Q, F[:, k], q)
        np.add.at(W, F[:, k], a2)
    E, cnt = _edges(F, n)
    # open borders: a plane through the edge, square to its triangle, keeps the outline
    bk = set((E[cnt == 1][:, 0] * n + E[cnt == 1][:, 1]).tolist())
    if bk:
        bk = np.array(sorted(bk))
        for a, b in ((0, 1), (1, 2), (2, 0)):
            lo, hi = np.minimum(F[:, a], F[:, b]), np.maximum(F[:, a], F[:, b])
            m = np.isin(lo * n + hi, bk)
            if m.any():
                d = V[F[m, b]] - V[F[m, a]]
                nb = np.cross(d, nr[m])
                l = np.linalg.norm(nb, axis=1)
                w = l * l
                qb = quad(nb / np.maximum(l, 1e-30)[:, None], V[F[m, a]], w)
                for s in (a, b):
                    np.add.at(Q, F[m, s], qb)
                    np.add.at(W, F[m, s], w)

    def err(Qe, p):
        x, y, z = p.T
        return (Qe[:, 0]*x*x + 2*Qe[:, 1]*x*y + 2*Qe[:, 2]*x*z + 2*Qe[:, 3]*x + Qe[:, 4]*y*y + 2*Qe[:, 5]*y*z
                + 2*Qe[:, 6]*y + Qe[:, 7]*z*z + 2*Qe[:, 8]*z + Qe[:, 9])
    for tol in tols:
        for _ in range(60):
            if len(F) < 5:
                break
            E, cnt = _edges(F, n)
            a, b = E.T
            Qe, We = Q[a] + Q[b], np.maximum(W[a] + W[b], 1e-30)
            P = np.stack([V[a], V[b], (V[a] + V[b]) / 2])
            C = np.stack([err(Qe, p) for p in P]) / We
            best = C.argmin(0)
            cost = np.maximum(C[best, np.arange(len(E))], 0)
            L = np.linalg.norm(V[a] - V[b], axis=1)
            ok = (cost < tol * tol) & (cnt <= 2)
            if not ok.any():
                break
            e = np.flatnonzero(ok)
            # cheap and short edges first, random among similar ones so that many can go at once
            rank = np.log10(cost[e] / (tol * tol) + 1e-4) + 0.7 * np.log10(L[e] / tol + 1e-3) + rng.random(len(e))
            rank = rank.argsort().argsort().astype(float)
            rv = np.minimum(_vmin(a[e], rank, n), _vmin(b[e], rank, n))
            rt = rv[F].min(1)
            rr = np.full(n, np.inf)
            for k in range(3):
                np.minimum.at(rr, F[:, k], rt)
            take = e[(rr[a[e]] == rank) & (rr[b[e]] == rank)]
            # no triangle around it may turn over or become a sliver
            own = np.full(n, -1)
            own[a[take]] = take
            own[b[take]] = take
            of = own[F]
            tr = np.flatnonzero((of >= 0).any(1))
            eo = of[tr].max(1)
            Vn = V.copy()
            pn = P[best[take], take]
            Vn[a[take]] = pn
            Vn[b[take]] = pn
            keep = (of[tr] >= 0).sum(1) < 2
            t0, t1 = V[F[tr]], Vn[F[tr]]
            n0 = np.cross(t0[:, 1] - t0[:, 0], t0[:, 2] - t0[:, 0])
            n1 = np.cross(t1[:, 1] - t1[:, 0], t1[:, 2] - t1[:, 0])
            l0, l1 = np.linalg.norm(n0, axis=1), np.linalg.norm(n1, axis=1)
            bad = keep & (np.einsum("ij,ij->i", n0, n1) < 0.3 * l0 * l1) & (l0 > 1e-9 * tol * tol)
            take = np.setdiff1d(take, eo[bad])
            if not len(take):
                break
            ta, tb = a[take], b[take]
            V[ta] = P[best[take], take]
            Q[ta] += Q[tb]
            W[ta] += W[tb]
            m = np.arange(n)
            m[tb] = ta
            F = m[F]
            g = (F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])
            F, fid = F[g], fid[g]
            # two triangles folded onto each other: both go
            s = np.sort(F, axis=1)
            _, ix, inv, c = np.unique(s[:, 0] * n * n + s[:, 1] * n + s[:, 2] if n < 2_000_000 else s, axis=None if n < 2_000_000 else 0,
                                      return_index=True, return_inverse=True, return_counts=True)
            g = np.zeros(len(F), bool)
            g[ix] = True
            F, fid = F[g], fid[g]
            if len(take) < 0.004 * len(F):
                break
        used, Fi = np.unique(F, return_inverse=True)
        out.append((V[used] + c0, Fi.reshape(-1, 3), fid.copy()))
        if len(used) < n * 0.7:                       # drop what is gone (faster from here on)
            V, Q, W, F, n = V[used], Q[used], W[used], Fi.reshape(-1, 3), len(used)
    return out


def corners(V, F, fid, angle=32.0):
    """split vertices at edges: corners of one vertex stay together across triangles of the same CAD face or
    meeting flatter than `angle`.  Vertices numbered in the order the triangles use them."""
    T = V[F]
    nr = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    nr /= np.maximum(np.linalg.norm(nr, axis=1), 1e-30)[:, None]
    m, n = len(F), len(V)
    tri = np.tile(np.arange(m), 3)
    ca = np.concatenate([np.arange(m) * 3 + k for k in (0, 1, 2)])
    cb = np.concatenate([np.arange(m) * 3 + k for k in (1, 2, 0)])
    va, vb = F.ravel()[ca], F.ravel()[cb]
    sw = va > vb
    c1, c2 = np.where(sw, cb, ca), np.where(sw, ca, cb)
    key = np.minimum(va, vb) * n + np.maximum(va, vb)
    o = np.argsort(key, kind="stable")
    i, j = o[:-1], o[1:]
    s = key[i] == key[j]
    i, j = i[s], j[s]
    s = (fid[tri[i]] == fid[tri[j]]) | (np.einsum("ij,ij->i", nr[tri[i]], nr[tri[j]]) > np.cos(np.radians(angle)))
    i, j = i[s], j[s]
    r, c = np.concatenate([c1[i], c2[i]]), np.concatenate([c1[j], c2[j]])
    _, lab = connected_components(coo_matrix((np.ones(len(r), np.int8), (r, c)), shape=(3 * m, 3 * m)), directed=False)
    _, first, inv = np.unique(lab, return_index=True, return_inverse=True)
    order = np.argsort(np.argsort(first))              # by first use
    I = order[inv.ravel()]
    P = np.empty((len(first), 3))
    P[I] = V[F.ravel()]
    return P, I.reshape(-1, 3)

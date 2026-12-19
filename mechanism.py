"""Mechanism layer for a full layout:
   design-intent rules -> rigid groups -> exact joints -> global mobility (loops included)
   -> kinematic sweep with drift correction -> grid-accelerated interference check."""
import re
import numpy as np
from kinesim import screw_dof, tri_tri, rodrigues

FASTENER = re.compile(r"螺丝|螺絲|螺栓|螺钉|螺釘|螺母|螺帽|挡圈|擋圈|垫圈|墊圈|锁紧|鎖緊|弹垫|平垫|(?<![Ss]crew )(?<![Ss]crew_)(?<![Ss]crew)[Nn]ut|"
                      # 'screw' but not a lead screw / ball screw (those drive motion)
                      r"(?<![Ll]ead )(?<![Ll]ead)(?<![Ll]ead_)(?<![Bb]all )(?<![Bb]all)(?<![Bb]all_)[Ss]crew|"
                      # ISO / McMaster style fastener names: M3x8 SHCS, BHCS, FHCS, washers, heat-set inserts
                      r"\b(?:S?BHCS|FHCS|SHCS|SHSS|BHS|HHCS)|[Ww]asher|\b[Bb]olt|\bDIN[\s_-]?\d{3,4}|\bISO[\s_-]?\d{4,5}|"
                      r"[Hh]eat[\s_-]?[Ss]et|\bM\d+(?:\.\d+)?\s?[xX×]\s?\d+(?:\.\d+)?\b")
# the nut of a lead screw (T8/8_nut, Tr8x2 nut, lead screw nut, ball nut, 丝杆螺母) drives the motion: as a
# fastener it welded screw, nut and bed into one body and the printer's Z screw never turned
LEAD_NUT = re.compile(r"(?<![A-Za-z0-9])T[Rr]?\d+(?:\s*[/xX×*]\s*\d+)?[\s_-]*(?:brass[\s_-]*)?nut|lead[\s_-]*(?:screw[\s_-]*)?nut|"
                      r"(?<![A-Za-z0-9])ball[\s_-]*(?:screw[\s_-]*)?nut|(?<![A-Za-z0-9])SFU\d|丝杆螺母|絲桿螺帽|絲桿螺母|丝杠螺母|絲槓螺帽|滚珠螺母|滾珠螺帽", re.I)


class _NotLeadNut:
    """FASTENER.search, except for the nut of a lead screw"""
    def __init__(self, rx):
        self.rx = rx

    def search(self, t, *a):
        return None if LEAD_NUT.search(t) else self.rx.search(t, *a)


FASTENER = _NotLeadNut(FASTENER)
BEARING = re.compile(r"轴承_|軸承_|深沟球轴承|BBD\d")


# ------------------------------------------------------------------ union find
class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def f(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def u(self, a, b):
        a, b = self.f(a), self.f(b)
        if a != b:
            self.p[a] = b
            return True
        return False


def perp_basis(d):
    a = np.array([1.0, 0, 0]) if abs(d[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(d, a)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(d, e1)


# ------------------------------------------------------------------ joint constraint rows
def joint_rows(j, poses):
    """Rows over the 12 unknowns [w1, v1, w2, v2] (v = velocity of the body point at world origin)."""
    R1, t1 = poses[j["g1"]]
    d = R1 @ j["d"]
    p = R1 @ j["p"] + t1
    e1, e2 = perp_basis(d)
    rows = []

    def add(cw, cv):
        rows.append(np.concatenate([-cw, -cv, cw, cv]))
    if j["kind"] == "W":
        # weld: a body held where it is (a fixed neighbour kept in a reduced mechanism, see assess)
        for e in np.eye(3):
            add(e, np.zeros(3))                       # same order as joint_residual: rotation, then point
        for e in np.eye(3):
            add(np.cross(p, e), e)
        return np.array(rows)
    if j["kind"] == "K":
        import cams                                   # cam pair: in touch along the contact normal
        return cams.rows(j, poses)
    if j["kind"] == "H":
        # screw pair: only the lead ties them (sliding along d = pitch x turning about d).  Sideways the
        # nut floats on the screw, as a nut does on a real lead screw (a little play, spherical seats):
        # the guides carry the carriage, and a screw a hair off the rails must not bind it
        add(np.cross(p, d) - j.get("pitch", 8.0 / (2 * np.pi)) * d, d)
        return np.array(rows)
    if j["kind"] in ("R", "C"):
        for e in (e1, e2):
            add(e, np.zeros(3))                       # relative rotation only about d
        tdirs = (e1, e2) if j["kind"] in ("C", "H") else (e1, e2, d)
        for e in tdirs:
            add(np.cross(p, e), e)                    # relative velocity at p along e = 0
        if j["kind"] == "H":                          # screw pair: sliding along d = pitch x turning about d
            add(np.cross(p, d) - j.get("pitch", 8.0 / (2 * np.pi)) * d, d)
    elif j["kind"] == "P":
        for e in (e1, e2, d):
            add(e, np.zeros(3))                       # no relative rotation
        for e in (e1, e2):
            add(np.cross(p, e), e)
    return np.array(rows)


def joint_residual(j, poses):
    """Position-level error of a joint (for drift correction), same row count as joint_rows."""
    if j["kind"] == "K":
        import cams
        return cams.residual(j, poses)
    R1, t1 = poses[j["g1"]]
    R2, t2 = poses[j["g2"]]
    if j["kind"] == "W":
        Rrel = R2 - R1
        w = 0.5 * np.array([Rrel[2, 1] - Rrel[1, 2], Rrel[0, 2] - Rrel[2, 0], Rrel[1, 0] - Rrel[0, 1]])
        p = np.asarray(j["p"], float)
        return np.r_[w, (R2 @ p + t2) - (R1 @ p + t1)]
    d1, d2 = R1 @ j["d"], R2 @ j["d2"]
    p1, p2 = R1 @ j["p"] + t1, R2 @ j["p2"] + t2
    e1, e2 = perp_basis(d1)
    rot_err = np.cross(d1, d2)                        # ~ rotation needed (small)
    res = []
    if j["kind"] == "H":
        return np.array([0.0])                        # along the screw: set by the turning, not corrected
    if j["kind"] in ("R", "C"):
        res += [rot_err @ e1, rot_err @ e2]
        diff = p2 - p1
        if j["kind"] == "C":
            res += [diff @ e1, diff @ e2]
        elif j["kind"] == "H":
            res += [diff @ e1, diff @ e2, 0.0]        # along the screw: set by the turning, not corrected
        else:
            res += [diff @ e1, diff @ e2, diff @ d1]
    elif j["kind"] == "P":
        Rrel = R2 @ j["R2_0"] - R1 @ j["R1_0"]
        w = 0.5 * np.array([Rrel[2, 1] - Rrel[1, 2], Rrel[0, 2] - Rrel[2, 0], Rrel[1, 0] - Rrel[0, 1]])
        res += [w @ e1, w @ e2, w @ d1]
        diff = p2 - p1
        res += [diff @ e1, diff @ e2]
    return np.array(res)


def _svd(M, want_u=True):
    """full SVD; LAPACK's fast divide-and-conquer driver now and then fails to converge on these
    (nearly rank-deficient) matrices, the slower QR driver does not"""
    if not np.isfinite(M).all():
        raise np.linalg.LinAlgError("non-finite matrix")
    # want_u=False: all of V is wanted, not all of U: with more rows than unknowns (the usual case, 5 rows
    # a joint) the reduced SVD already has the whole V and skips a rows x rows U (3900 x 3900 on a printer)
    full = want_u or M.shape[0] < M.shape[1]
    try:
        return np.linalg.svd(M, full_matrices=full)
    except np.linalg.LinAlgError:
        import scipy.linalg
        return scipy.linalg.svd(M, full_matrices=full, lapack_driver="gesvd")


_SVD_CACHE = {}
_SVD_BYTES = [0]


def _svd_cached(M):
    """_svd(M, want_u=False), remembered by the exact bytes of M.  In a sweep only the chain being driven
    moves; the other chains of the machine give the very same block at every step (a printer: 40 blocks
    per solve, one of them changing)."""
    import hashlib
    key = (M.shape, hashlib.blake2b(np.ascontiguousarray(M).view(np.uint8), digest_size=20).digest())
    hit = _SVD_CACHE.get(key)
    if hit is not None:
        return hit
    got = _svd(M, want_u=False)
    nb = got[1].nbytes + got[2].nbytes
    if _SVD_BYTES[0] + nb > 150e6:                        # keep it under ~150 MB a worker
        _SVD_CACHE.clear()
        _SVD_BYTES[0] = 0
    _SVD_CACHE[key] = (None, got[1], got[2])
    _SVD_BYTES[0] += nb
    return _SVD_CACHE[key]


def block_lstsq(M, r, fixed):
    """Least-squares (minimum norm) solution of M x = r with the unknowns `fixed` held at 0 (the ground),
    solved block by block: with the ground held, chains hanging off it separately share no rows, so one
    small solve each instead of one dense solve over the whole machine (2700 unknowns: 1.3 s each)."""
    from scipy.sparse import csr_matrix, bmat
    from scipy.sparse.csgraph import connected_components
    n = M.shape[1]
    keep = np.ones(n, bool)
    keep[np.asarray(fixed, dtype=np.int64)] = False
    cols = np.nonzero(keep)[0]
    S = M[:, cols]
    nz = S != 0
    rows = np.nonzero(nz.any(1))[0]
    S, rr, nz = S[rows], r[rows], nz[rows]
    x = np.zeros(n)
    if not len(rows):
        return x
    B = csr_matrix(nz)
    _, lab = connected_components(bmat([[None, B], [B.T, None]]), directed=False)
    rl, cl = lab[:len(rows)], lab[len(rows):]
    order_r, order_c = np.argsort(rl, kind="stable"), np.argsort(cl, kind="stable")
    ur, sr = np.unique(rl[order_r], return_index=True)
    uc, scc = np.unique(cl[order_c], return_index=True)
    rg = dict(zip(ur, np.split(order_r, sr[1:])))
    for c, ci in zip(uc, np.split(order_c, scc[1:])):
        ri = rg.get(c)
        if ri is not None:
            x[cols[ci]] = np.linalg.lstsq(S[np.ix_(ri, ci)], rr[ri], rcond=None)[0]
    return x


def mobility(joints, groups, ground, poses, Lsc, belts=None):
    """Null space of all joint constraints with the ground fixed. Returns basis (k, 6*len(groups)).
    belts: belt-drive constraint chains (belts.py) coupling the bodies the belts run over."""
    idx = {g: k for k, g in enumerate(groups)}
    n = len(groups)
    scale = np.tile(np.r_[np.full(3, Lsc), np.ones(3)], n)          # unknowns [w*L, v]
    # With the ground fixed, the bodies hanging off it in separate chains (found by following the joints
    # without passing through the ground) cannot affect each other: the constraint matrix is block-diagonal
    # and its null space is the sum of the blocks' null spaces.  One SVD per block instead of one over the
    # whole machine (a 450-body printer: 2700 unknowns, ~30 s per solve; its largest chain has 1240, ~2.5 s).
    # Same space, same tolerance (relative to the largest singular value of the whole matrix).
    par = list(range(n))

    def root(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    gi = idx[ground]
    for j in joints:
        a, b = idx[j["g1"]], idx[j["g2"]]
        if a != gi and b != gi:
            par[root(a)] = root(b)
    comp = {}
    for k in range(n):
        if k != gi:
            comp.setdefault(root(k), []).append(k)
    jrows = {}
    for j in joints:
        a, b = idx[j["g1"]], idx[j["g2"]]
        if a == gi and b == gi:
            continue
        jrows.setdefault(root(b if a == gi else a), []).append((joint_rows(j, poses), a, b))
    parts, smax = [], 1.0                                # (the ground's own rows have singular values 1, 1/Lsc)
    for c, ks in comp.items():
        loc = {k: q for q, k in enumerate(ks)}
        m_ = 6 * len(ks)
        blk = []
        for r, a, b in jrows.get(c, []):
            full = np.zeros((len(r), m_))
            if a != gi:
                full[:, 6 * loc[a]:6 * loc[a] + 6] += r[:, :6]
            if b != gi:
                full[:, 6 * loc[b]:6 * loc[b] + 6] += r[:, 6:]
            blk.append(full)
        sc = scale[np.concatenate([np.arange(6 * k, 6 * k + 6) for k in ks])]
        if blk:
            _, S, Vt = _svd_cached(np.vstack(blk) / sc[None])
            S = np.concatenate([S, np.zeros(Vt.shape[0] - len(S))])
        else:                                            # a body joined to nothing: free in all 6 directions
            S, Vt = np.zeros(m_), np.eye(m_)
        smax = max(smax, float(S.max()) if len(S) else 0.0)
        parts.append((ks, S, Vt, sc))
    blocks = []
    for ks, S, Vt, sc in parts:
        nb = Vt[S < 1e-7 * smax] / sc[None]
        if len(nb):
            full = np.zeros((len(nb), 6 * n))
            for q, k in enumerate(ks):
                full[:, 6 * k:6 * k + 6] = nb[:, 6 * q:6 * q + 6]
            blocks.append(full)
    null = np.vstack(blocks) if blocks else np.zeros((0, 6 * n))
    if belts and len(null):
        # belt drives: their rows come from the belt as drawn (tangent points read off the mesh), so two
        # spans that should say the same thing differ a little.  They are applied on the joints' motions
        # and only clearly independent conditions are kept; the others are the same condition read twice.
        from belts import rows as belt_rows, point_rows
        br = belt_rows(belts, idx, poses)
        if br:
            # measure every motion by how fast it moves the belt's ends (a pulley turning 1 rad/s moves its
            # rim 6 mm/s, a carriage 1 mm/s moves its clamp 1 mm/s): then one tolerance fits all
            Pm = point_rows(belts, idx, poses)                 # (3K, 6n): velocity of each belt end
            Vm = null @ Pm.T
            U, Sv, _ = _svd(Vm)
            # (null rows have unit size: a motion that moves a belt end by less than 1/500 of that only
            # leaks into it numerically, after a long sweep, and is left alone)
            q = int((Sv > 2e-3).sum()) if Sv.size else 0
            touched = (U[:, :q] / Sv[:q]).T @ null              # unit belt-end speed
            untouched = U[:, q:].T @ null
            Bn = np.array(br) @ touched.T
            _, Sb, Wt = _svd(Bn)
            k = int((Sb > 0.05).sum())
            null = np.vstack([Wt[k:] @ touched, untouched])
            null = null / np.linalg.norm(null * scale[None], axis=1, keepdims=True)
    return null


def apply_twist(pose, w, v, ds):
    """Integrate a constant twist (w, v at the world origin) over parameter ds (any sign)."""
    R, t = pose
    wn = np.linalg.norm(w)
    ang = wn * ds                                   # signed rotation angle
    if abs(ang) > 1e-12:
        k = w / wn
        Rd = rodrigues(k, ang)
        q = np.cross(w, v) / (w @ w)                # point on the screw axis
        pitch = (w @ v) / (w @ w)                   # translation per radian along the axis
        td = q - Rd @ q + k * pitch * ang
    else:
        Rd = np.eye(3)
        td = v * ds
    return Rd @ R, Rd @ t + td


# ------------------------------------------------------------------ grid collision
CELL = 30.0


_TPL = {}


def _template(n):
    """barycentric weights of the n*n sub-triangles of a uniformly split triangle: (n*n, 3, 3)"""
    if n not in _TPL:
        W = []
        for a in range(n):
            for b in range(n - a):
                p = lambda i, j: ((n - i - j) / n, i / n, j / n)
                W.append((p(a, b), p(a + 1, b), p(a, b + 1)))
                if b < n - a - 1:
                    W.append((p(a + 1, b), p(a + 1, b + 1), p(a, b + 1)))
        _TPL[n] = np.array(W)
    return _TPL[n]


def tri_bounds(T):
    """(T.min(1), T.max(1)) of an (n, 3, 3) triangle soup (Rust when available: same numbers, one pass)"""
    nat = _native()
    if nat is not None and isinstance(T, np.ndarray) and T.dtype == np.float64 and T.ndim == 3:
        return nat.bounds(np.ascontiguousarray(T))
    return T.min(1), T.max(1)


def xform(X, R, t=None):
    """X @ R.T (+ t): points or triangles moved rigidly.  The Rust version adds the products in the order
    NumPy's matmul (OpenBLAS) does, so the coordinates are the same to the last bit; it needs a CPU with
    hardware FMA (native.py checks)"""
    nat = _native()
    if nat is not None and getattr(nat, "_fma", False) and isinstance(X, np.ndarray) and X.dtype == np.float64 \
            and X.shape[-1:] == (3,) and X.ndim >= 2 and X.shape[-2] >= 2:
        # (a single row is a vector-matrix product in NumPy, added in another order: left to NumPy)
        return nat.transform(np.ascontiguousarray(X), np.ascontiguousarray(R, np.float64),
                             None if t is None else np.ascontiguousarray(t, np.float64))
    return X @ R.T + t if t is not None else X @ R.T


def subdivide(T, emax=CELL, *labels):
    """Split triangles so that every edge <= emax (one uniform n*n split per triangle). Labels are carried along."""
    labels = list(labels)
    if len(T) == 0:
        return (T, *labels)
    nat = _native()
    if nat is not None and isinstance(T, np.ndarray) and T.dtype == np.float64 and T.ndim == 3:
        r = nat.subdivide(np.ascontiguousarray(T), float(emax))
        if r is None:
            return (T, *labels)
        T2, src = r
        return (T2, *[l[src] for l in labels])
    e = np.linalg.norm(T[:, [1, 2, 0]] - T, axis=2).max(1)
    n = np.maximum(1, np.ceil(e / emax - 1e-9)).astype(np.int64)
    if (n == 1).all():
        return (T, *labels)
    outT = [T[n == 1]]
    outL = [[l[n == 1] for l in labels]]
    for k in np.unique(n[n > 1]):
        idx = np.nonzero(n == k)[0]
        W = _template(int(k))                                     # (m, 3, 3)
        step = max(1, 4_000_000 // len(W))
        for c in range(0, len(idx), step):
            ii = idx[c:c + step]
            outT.append(np.einsum("mvw,iwc->imvc", W, T[ii]).reshape(-1, 3, 3))
            outL.append([np.repeat(l[ii], len(W)) for l in labels])
    T2 = np.concatenate(outT)
    return (T2, *[np.concatenate([o[q] for o in outL]) for q in range(len(labels))])


def _cells(T, cell):
    lo = np.floor(T.min(1) / cell).astype(np.int64)
    hi = np.floor(T.max(1) / cell).astype(np.int64)
    sz = hi - lo + 1
    n = np.prod(sz, axis=1)
    idx = np.repeat(np.arange(len(T)), n)
    lo_r = np.repeat(lo, n, 0)
    sz_r = np.repeat(sz, n, 0)
    local = np.arange(len(idx)) - np.repeat(np.cumsum(n) - n, n)
    ix = local % sz_r[:, 0]
    iy = (local // sz_r[:, 0]) % sz_r[:, 1]
    iz = local // (sz_r[:, 0] * sz_r[:, 1])
    c = lo_r + np.stack([ix, iy, iz], 1)
    key = (c[:, 0] * 73856093) ^ (c[:, 1] * 19349663) ^ (c[:, 2] * 83492791)
    return idx, key


def narrow(A, B, a, b):
    """exact triangle-pair test; replaced by the GPU version when one is available (see gpu.py)"""
    return tri_tri(A[a], B[b])


def grid_of(T, sel, cell):
    """sorted cell table of triangles T[sel] (reusable for a static set)"""
    nat = _native()
    if nat is not None and isinstance(T, np.ndarray) and T.dtype == np.float64:
        return nat.grid_table(np.ascontiguousarray(T), np.ascontiguousarray(sel, np.int64), float(cell))
    i, k = _cells(T[sel], cell)
    i = sel[i]
    o = np.argsort(k, kind="stable")
    k, i = k[o], i[o]
    u, st, c = np.unique(k, return_index=True, return_counts=True)
    return i, u, st, c


def _cell_pairs(A, B, sa, sb, cell, lim=4000, depth=0, bgrid=None, box=None):
    """Yield candidate (a, b) index chunks. Crowded cells are refined recursively (adaptive grid)."""
    if depth > 0:
        # refining below the triangle size only multiplies big triangles into many cells: stop and pair directly
        ext = max(np.ptp(A[sa], axis=1).max() if len(sa) else 0, np.ptp(B[sb], axis=1).max() if len(sb) else 0)
        if ext > 4 * cell:
            CH = 2_000_000
            rows = max(1, CH // max(len(sb), 1))
            if box is not None:
                # only the pairs whose boxes overlap: a long thin triangle (a 350 mm rod) against a finely
                # meshed part gave tens of millions of pairs here, each then looked up one by one in the
                # bounds of millions of static triangles.  Same test, done on contiguous rows.
                Amn, Amx, Bmn, Bmx = box
                bmn, bmx = Bmn[sb], Bmx[sb]
                for r0 in range(0, len(sa), rows):
                    aa = sa[r0:r0 + rows]
                    amn, amx = Amn[aa], Amx[aa]
                    m = (amn[:, 0, None] <= bmx[None, :, 0]) & (amx[:, 0, None] >= bmn[None, :, 0])
                    for d in (1, 2):
                        m &= (amn[:, d, None] <= bmx[None, :, d]) & (amx[:, d, None] >= bmn[None, :, d])
                    i, j = np.nonzero(m)
                    if len(i):
                        yield aa[i], sb[j]
                return
            for r0 in range(0, len(sa), rows):
                aa = sa[r0:r0 + rows]
                yield np.repeat(aa, len(sb)), np.tile(sb, len(aa))
            return
    ia, ua, st_a, ca = grid_of(A, sa, cell)
    ib, ub, st_b, cb = bgrid if bgrid is not None else grid_of(B, sb, cell)
    common, xa, xb = np.intersect1d(ua, ub, return_indices=True)
    na_, nb_ = ca[xa], cb[xb]
    load = na_.astype(np.int64) * nb_
    small = (load <= lim) | (cell < 0.6) | (depth >= 5)
    # small cells: vectorised emission
    sel = np.nonzero(small)[0]
    if len(sel):
        tot = load[sel]
        cs = np.cumsum(tot)
        CH = 2_000_000
        start = 0
        while start < len(sel):
            end = int(np.searchsorted(cs, (cs[start - 1] if start else 0) + CH, side="right"))
            end = max(end, start + 1)
            s_ = sel[start:end]
            n = load[s_]
            loc = np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n)
            nbr = np.repeat(nb_[s_], n)
            a = ia[np.repeat(st_a[xa[s_]], n) + loc // nbr]
            b = ib[np.repeat(st_b[xb[s_]], n) + loc % nbr]
            yield a, b
            start = end
    # crowded cells: refine
    for c in np.nonzero(~small)[0]:
        a0, na = st_a[xa[c]], na_[c]
        b0, nb = st_b[xb[c]], nb_[c]
        yield from _cell_pairs(A, B, ia[a0:a0 + na], ib[b0:b0 + nb], cell / 4.0, lim, depth + 1, box=box)


def _native():
    """the Rust core (native.py) or None; imported on first use (native imports this module)"""
    try:
        import native
    except Exception:
        return None
    return native.core


grid_hook = None          # set by gpu.install(): (A, StaticSet) -> crossing pairs
GRID_MIN = 2000


class StaticSet:
    """A triangle set that does not move during a sweep: bounds and grid are computed once."""
    def __init__(self, B, cell=CELL):
        self.B = B
        self.Bmin, self.Bmax = tri_bounds(B)
        self.lo, self.hi = (self.Bmin.min(0), self.Bmax.max(0)) if len(B) else (np.zeros(3), np.zeros(3))
        self.grid = grid_of(B, np.arange(len(B)), cell) if len(B) else None
        self.cell = cell


def collide_grid(A, B, cell=CELL, excl=None, first=True, batch=1_500_000, accept=None, abox=None, bbox=None):
    """Triangle soups A, B (already subdivided; B may be a StaticSet).
    Returns intersecting index pairs (early exit if first).  abox / bbox: per-triangle bounds already known."""
    stat = B if isinstance(B, StaticSet) else None
    if stat is not None:
        B = stat.B
    if len(A) == 0 or len(B) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    Amin, Amax = abox if abox is not None else tri_bounds(A)
    if stat is not None:
        Bmin, Bmax = stat.Bmin, stat.Bmax
        lo = np.maximum(Amin.min(0), stat.lo) - 1e-6
        hi = np.minimum(Amax.max(0), stat.hi) + 1e-6
    else:
        Bmin, Bmax = bbox if bbox is not None else tri_bounds(B)
        lo = np.maximum(Amin.min(0), Bmin.min(0)) - 1e-6
        hi = np.minimum(Amax.max(0), Bmax.max(0)) + 1e-6
    if np.any(lo > hi):
        return np.zeros(0, int), np.zeros(0, int)
    sa = np.nonzero(np.all((Amax >= lo) & (Amin <= hi), 1))[0]
    if stat is not None:
        sb, bgrid = None, stat.grid
    else:
        sb, bgrid = np.nonzero(np.all((Bmax >= lo) & (Bmin <= hi), 1))[0], None
        if len(sb) == 0:
            return np.zeros(0, int), np.zeros(0, int)
    if len(sa) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    out_a, out_b = [], []
    if stat is not None and grid_hook is not None and len(sa) >= GRID_MIN and stat.cell == cell:
        # GPU: broad phase and exact test together; exclusions and the touching-face filter stay on the CPU.
        # One GPU thread walks all cells of its triangle: a long thin one (the facets of a 350 mm rod) would
        # keep the whole launch waiting, and the kernel looks at no more than 7 cells a side.  Those few go
        # to the CPU grid below, which refines them properly.
        long_ = (Amax[sa] - Amin[sa]).max(1) > cell
        sg = sa[~long_]
        got = grid_hook(A[sg] if len(sg) < len(A) else A, stat) if len(sg) >= GRID_MIN else None
        if got is not None:
            a, b = got
            if len(a):
                k = np.unique(sg[a].astype(np.int64) * (len(B) + 1) + b)
                a, b = k // (len(B) + 1), k % (len(B) + 1)
                if excl is not None:
                    k = ~excl(a, b)
                    a, b = a[k], b[k]
                if accept is not None and len(a):
                    k = accept(a, b)
                    a, b = a[k], b[k]
            sa = sa[long_]
            if (len(a) and first) or not len(sa):
                return a.astype(int), b.astype(int)
            if len(a):
                out_a.append(a.astype(int))
                out_b.append(b.astype(int))
    nat = _native()
    if nat is not None:
        # the same candidate chunks in the same order, the exact test done in Rust (native.py)
        f64 = lambda x: np.ascontiguousarray(x, np.float64)
        ex_ = None if excl is None else (lambda a, b: np.ascontiguousarray(excl(a, b), bool))
        ac_ = None if accept is None else (lambda a, b: np.ascontiguousarray(accept(a, b), bool))
        a, b = nat.cell_loop(f64(A), f64(B), np.ascontiguousarray(sa, np.int64),
                             None if sb is None else np.ascontiguousarray(sb, np.int64),
                             None if bgrid is None else tuple(np.ascontiguousarray(x, np.int64) for x in bgrid),
                             float(cell), f64(Amin), f64(Amax), f64(Bmin), f64(Bmax), ex_, ac_, bool(first))
        if len(a):
            out_a.append(a)
            out_b.append(b)
    for a, b in (_cell_pairs(A, B, sa, sb, cell, bgrid=bgrid, box=(Amin, Amax, Bmin, Bmax)) if nat is None else ()):
        ov = np.all((Amin[a] <= Bmax[b]) & (Amax[a] >= Bmin[b]), 1)
        a, b = a[ov], b[ov]
        if len(a):          # the same pair can be met in several cells
            k = np.unique(a.astype(np.int64) * (len(B) + 1) + b)
            a, b = k // (len(B) + 1), k % (len(B) + 1)
        if excl is not None and len(a):
            k = ~excl(a, b)
            a, b = a[k], b[k]
        if len(a):
            h = narrow(A, B, a, b)
            if accept is not None and h.any():
                k = np.nonzero(h)[0]
                h[k[~accept(a[k], b[k])]] = False
            if h.any():
                out_a.append(a[h])
                out_b.append(b[h])
                if first:
                    break
    if not out_a:
        return np.zeros(0, int), np.zeros(0, int)
    a = np.concatenate(out_a)
    b = np.concatenate(out_b)
    k = np.unique(a.astype(np.int64) * (len(B) + 1) + b)
    return k // (len(B) + 1), k % (len(B) + 1)

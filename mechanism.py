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


def _svd(M):
    """full SVD; LAPACK's fast divide-and-conquer driver now and then fails to converge on these
    (nearly rank-deficient) matrices, the slower QR driver does not"""
    if not np.isfinite(M).all():
        raise np.linalg.LinAlgError("non-finite matrix")
    try:
        return np.linalg.svd(M, full_matrices=True)
    except np.linalg.LinAlgError:
        import scipy.linalg
        return scipy.linalg.svd(M, full_matrices=True, lapack_driver="gesvd")


def mobility(joints, groups, ground, poses, Lsc, belts=None):
    """Null space of all joint constraints with the ground fixed. Returns basis (k, 6*len(groups)).
    belts: belt-drive constraint chains (belts.py) coupling the bodies the belts run over."""
    idx = {g: k for k, g in enumerate(groups)}
    n = len(groups)
    rows = []
    for j in joints:
        r = joint_rows(j, poses)
        full = np.zeros((len(r), 6 * n))
        a, b = idx[j["g1"]], idx[j["g2"]]
        full[:, 6 * a:6 * a + 6] += r[:, :6]
        full[:, 6 * b:6 * b + 6] += r[:, 6:]
        rows.append(full)
    gi = idx[ground]
    G = np.zeros((6, 6 * n))
    G[:, 6 * gi:6 * gi + 6] = np.eye(6)
    A = np.vstack(rows + [G])
    scale = np.tile(np.r_[np.full(3, Lsc), np.ones(3)], n)          # unknowns [w*L, v]
    As = A / scale[None]
    _, S, Vt = _svd(As)
    S = np.concatenate([S, np.zeros(Vt.shape[0] - len(S))])
    null = Vt[S < 1e-7 * S[0]] / scale[None]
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


def subdivide(T, emax=CELL, *labels):
    """Split triangles so that every edge <= emax (one uniform n*n split per triangle). Labels are carried along."""
    labels = list(labels)
    if len(T) == 0:
        return (T, *labels)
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
    i, k = _cells(T[sel], cell)
    i = sel[i]
    o = np.argsort(k, kind="stable")
    k, i = k[o], i[o]
    u, st, c = np.unique(k, return_index=True, return_counts=True)
    return i, u, st, c


def _cell_pairs(A, B, sa, sb, cell, lim=4000, depth=0, bgrid=None):
    """Yield candidate (a, b) index chunks. Crowded cells are refined recursively (adaptive grid)."""
    if depth > 0:
        # refining below the triangle size only multiplies big triangles into many cells: stop and pair directly
        ext = max(np.ptp(A[sa], axis=1).max() if len(sa) else 0, np.ptp(B[sb], axis=1).max() if len(sb) else 0)
        if ext > 4 * cell:
            CH = 2_000_000
            rows = max(1, CH // max(len(sb), 1))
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
        yield from _cell_pairs(A, B, ia[a0:a0 + na], ib[b0:b0 + nb], cell / 4.0, lim, depth + 1)


grid_hook = None          # set by gpu.install(): (A, StaticSet) -> crossing pairs
GRID_MIN = 2000


class StaticSet:
    """A triangle set that does not move during a sweep: bounds and grid are computed once."""
    def __init__(self, B, cell=CELL):
        self.B = B
        self.Bmin, self.Bmax = B.min(1), B.max(1)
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
    Amin, Amax = abox if abox is not None else (A.min(1), A.max(1))
    if stat is not None:
        Bmin, Bmax = stat.Bmin, stat.Bmax
        lo = np.maximum(Amin.min(0), stat.lo) - 1e-6
        hi = np.minimum(Amax.max(0), stat.hi) + 1e-6
    else:
        Bmin, Bmax = bbox if bbox is not None else (B.min(1), B.max(1))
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
    if stat is not None and grid_hook is not None and len(sa) >= GRID_MIN and stat.cell == cell:
        # GPU: broad phase and exact test together; exclusions and the touching-face filter stay on the CPU
        got = grid_hook(A[sa] if len(sa) < len(A) else A, stat)
        if got is not None:
            a, b = got
            if len(a):
                k = np.unique(sa[a].astype(np.int64) * (len(B) + 1) + b)
                a, b = k // (len(B) + 1), k % (len(B) + 1)
                if excl is not None:
                    k = ~excl(a, b)
                    a, b = a[k], b[k]
                if accept is not None and len(a):
                    k = accept(a, b)
                    a, b = a[k], b[k]
            return a.astype(int), b.astype(int)
    out_a, out_b = [], []
    for a, b in _cell_pairs(A, B, sa, sb, cell, bgrid=bgrid):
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

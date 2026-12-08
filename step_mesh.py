"""Self-written B-Rep tessellator for STEP ADVANCED_FACEs.

Supported surfaces : PLANE, CYLINDRICAL, CONICAL, SPHERICAL, TOROIDAL, (rational) B-SPLINE
Supported curves   : LINE, CIRCLE, (rational) B-SPLINE
Method per face    : boundary loops -> surface parameter space (u,v), normalised so the target
                     triangle size is ~1 -> conforming Delaunay (split missing boundary segments)
                     -> keep triangles whose centroid is inside (even-odd, periodic-aware)
                     -> map back to 3D, orient to the face normal.
Also returns the analytic surface list (type, frame, radius ...) used for exact joint inference.
"""
import numpy as np
from scipy.spatial import Delaunay, cKDTree
from matplotlib.path import Path

TWO_PI = 2 * np.pi


# ============================================================ B-spline helpers
def expand_knots(mults, knots):
    return np.repeat(np.asarray(knots, float), np.asarray(mults, int))


def bspline_basis(U, p, t):
    """Basis matrix (len(t), n) for knot vector U, degree p. Vectorised Cox-de Boor."""
    t = np.clip(np.asarray(t, float), U[p], U[-p - 1])
    n = len(U) - p - 1
    m = len(U) - 1
    N = np.zeros((len(t), m))
    for i in range(m):
        N[:, i] = (U[i] <= t) & (t < U[i + 1])
    last = np.nonzero(U < U[-p - 1])[0][-1]          # put t == end into last non-empty span
    N[t >= U[-p - 1], :] = 0
    N[t >= U[-p - 1], last] = 1
    for k in range(1, p + 1):
        Nn = np.zeros((len(t), m - k))
        for i in range(m - k):
            d1, d2 = U[i + k] - U[i], U[i + k + 1] - U[i + 1]
            a = (t - U[i]) / d1 * N[:, i] if d1 > 0 else 0
            b = (U[i + k + 1] - t) / d2 * N[:, i + 1] if d2 > 0 else 0
            Nn[:, i] = a + b
        N = Nn
    return N[:, :n]


def bspline_local(U, p, t):
    """The p+1 non-zero basis functions at each t (Piegl & Tiller A2.2, vectorised over t).
    Returns (first, N): N[:, j] multiplies control point first + j.  Same values as bspline_basis but the
    cost does not grow with the number of control points (threads and belts have thousands)."""
    U = np.asarray(U, float)
    t = np.clip(np.asarray(t, float), U[p], U[-p - 1])
    last = np.nonzero(U < U[-p - 1])[0][-1]
    span = np.searchsorted(U, t, side="right") - 1
    span = np.where(t >= U[-p - 1], last, np.clip(span, p, last))
    N = np.zeros((len(t), p + 1))
    N[:, 0] = 1.0
    left = np.zeros((len(t), p + 1))
    right = np.zeros((len(t), p + 1))
    for j in range(1, p + 1):
        left[:, j] = t - U[span + 1 - j]
        right[:, j] = U[span + j] - t
        saved = np.zeros(len(t))
        for r in range(j):
            den = right[:, r + 1] + left[:, j - r]
            tmp = np.divide(N[:, r], den, out=np.zeros(len(t)), where=den != 0)
            N[:, r] = saved + right[:, r + 1] * tmp
            saved = left[:, j - r] * tmp
        N[:, j] = saved
    return span - p, N


# ============================================================ surfaces
class Surface:
    periodic_u = periodic_v = False
    period_u = period_v = TWO_PI

    def frame(self, M):
        self.o, self.ex, self.ey, self.ez = M[:3, 3], M[:3, 0], M[:3, 1], M[:3, 2]

    def local(self, P):
        d = P - self.o
        return d @ self.ex, d @ self.ey, d @ self.ez

    def singular_v(self):
        return []


class Plane(Surface):
    kind = "plane"

    def __init__(self, M):
        self.frame(M)

    def to_uv(self, P):
        x, y, _ = self.local(P)
        return np.stack([x, y], 1)

    def eval(self, uv):
        return self.o + uv[:, :1] * self.ex + uv[:, 1:] * self.ey

    def normal(self, uv):
        return np.tile(self.ez, (len(uv), 1))

    def steps(self, uv):
        ext = np.ptp(uv, 0).max() + 1e-9
        return ext / 8, ext / 8


MIN_BSPLINE_STEP = 0.25      # mm
BSPLINE_TURN = np.radians(7.5)   # most a B-spline facet may turn (see BSplineSurf.steps)
BSPLINE_KEEP = 20.0          # mm: B-spline faces at least this big keep their exact surface (cams.py)
EDGE_TOL = 0.01              # mm: a curved edge keeps only the points needed to stay this close to the curve


def _simplify(P, tol):
    """Douglas-Peucker: the fewest points of polyline P (n,3) that stay within tol of it (ends kept).
    B-spline edges came as 24..160 samples whatever their length: a 0.1 mm edge of a resistor had 24, and
    the faces around it were cut to match (12 000 triangles for a 1.2 mm SMD part, 83 of them)."""
    n = len(P)
    if n <= 2 or tol <= 0:
        return P
    keep = np.zeros(n, bool)
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j - i < 2:
            continue
        a, b = P[i], P[j]
        e = b - a
        L2 = float(e @ e)
        Q = P[i + 1:j] - a
        if L2 > 1e-30:
            t = np.clip(Q @ e / L2, 0.0, 1.0)
            d = np.linalg.norm(Q - t[:, None] * e, axis=1)
        else:
            d = np.linalg.norm(Q, axis=1)
        k = int(np.argmax(d))
        if d[k] > tol:
            m = i + 1 + k
            keep[m] = True
            stack.append((i, m))
            stack.append((m, j))
    return P[keep]


def _nseg(r):
    return int(np.clip(np.ceil(np.sqrt(max(r, 1e-6)) * 6), 16, 96))


class Cylinder(Surface):
    kind = "cylinder"
    periodic_u = True

    def __init__(self, M, r):
        self.frame(M)
        self.r = r

    def to_uv(self, P):
        x, y, z = self.local(P)
        return np.stack([np.arctan2(y, x), z], 1)

    def eval(self, uv):
        u, v = uv[:, :1], uv[:, 1:]
        return self.o + self.r * (np.cos(u) * self.ex + np.sin(u) * self.ey) + v * self.ez

    def normal(self, uv):
        u = uv[:, :1]
        return np.cos(u) * self.ex + np.sin(u) * self.ey

    def steps(self, uv):
        du = TWO_PI / _nseg(self.r)
        return du, max(self.r * du, np.ptp(uv[:, 1]) / 25 + 1e-9)


class Cone(Surface):
    kind = "cone"
    periodic_u = True

    def __init__(self, M, r, ang):
        self.frame(M)
        self.r, self.ta = r, np.tan(ang)
        self.ca, self.sa = np.cos(ang), np.sin(ang)

    def rad(self, v):
        return self.r + v * self.ta

    def to_uv(self, P):
        x, y, z = self.local(P)
        return np.stack([np.arctan2(y, x), z], 1)

    def eval(self, uv):
        u, v = uv[:, :1], uv[:, 1:]
        return self.o + self.rad(v) * (np.cos(u) * self.ex + np.sin(u) * self.ey) + v * self.ez

    def normal(self, uv):
        u = uv[:, :1]
        return self.ca * (np.cos(u) * self.ex + np.sin(u) * self.ey) - self.sa * self.ez

    def singular_v(self):
        return [-self.r / self.ta] if abs(self.ta) > 1e-12 else []

    def steps(self, uv):
        rm = max(abs(self.rad(uv[:, 1])).max(), 1e-3)
        du = TWO_PI / _nseg(rm)
        return du, max(rm * du, np.ptp(uv[:, 1]) / 25 + 1e-9)


class Sphere(Surface):
    kind = "sphere"
    periodic_u = True

    def __init__(self, M, r):
        self.frame(M)
        self.r = r

    def to_uv(self, P):
        x, y, z = self.local(P)
        return np.stack([np.arctan2(y, x), np.arctan2(z, np.hypot(x, y))], 1)

    def eval(self, uv):
        return self.o + self.r * self.normal(uv)

    def normal(self, uv):
        u, v = uv[:, :1], uv[:, 1:]
        return np.cos(v) * (np.cos(u) * self.ex + np.sin(u) * self.ey) + np.sin(v) * self.ez

    def singular_v(self):
        return [-np.pi / 2, np.pi / 2]

    def steps(self, uv):
        d = TWO_PI / _nseg(self.r)
        return d, d


class Torus(Surface):
    kind = "torus"
    periodic_u = periodic_v = True

    def __init__(self, M, R, r):
        self.frame(M)
        self.R, self.r = R, r

    def to_uv(self, P):
        x, y, z = self.local(P)
        return np.stack([np.arctan2(y, x), np.arctan2(z, np.hypot(x, y) - self.R)], 1)

    def eval(self, uv):
        u, v = uv[:, :1], uv[:, 1:]
        return (self.o + (self.R + self.r * np.cos(v)) * (np.cos(u) * self.ex + np.sin(u) * self.ey)
                + self.r * np.sin(v) * self.ez)

    def normal(self, uv):
        u, v = uv[:, :1], uv[:, 1:]
        return np.cos(v) * (np.cos(u) * self.ex + np.sin(u) * self.ey) + np.sin(v) * self.ez

    def steps(self, uv):
        return TWO_PI / _nseg(self.R + self.r), TWO_PI / _nseg(self.r)


class BSplineSurf(Surface):
    kind = "bspline"

    def __init__(self, pu, pv, ctrl, Uk, Vk, W=None, uclosed=False, vclosed=False):
        self.pu, self.pv, self.C = pu, pv, np.asarray(ctrl, float)
        self.Uk, self.Vk = Uk, Vk
        self.W = np.ones(self.C.shape[:2]) if W is None else np.asarray(W, float)
        self._Cw = None
        self.urange = (Uk[pu], Uk[-pu - 1])
        self.vrange = (Vk[pv], Vk[-pv - 1])
        self.periodic_u, self.periodic_v = uclosed, vclosed
        self.period_u = self.urange[1] - self.urange[0]
        self.period_v = self.vrange[1] - self.vrange[0]
        g = 90
        uu = np.linspace(*self.urange, g)
        vv = np.linspace(*self.vrange, g)
        UU, VV = np.meshgrid(uu, vv, indexing="ij")
        self.guv = np.stack([UU.ravel(), VV.ravel()], 1)
        self.gP = self.eval(self.guv)
        self.tree = cKDTree(self.gP)

    def eval(self, uv):
        # a closed direction wraps: a boundary loop starting on the seam unwraps to [u1, u1 + period] (the
        # whole side of a free-outline cam was evaluated past its knots and collapsed to a 9 mm sliver)
        u, v = uv[:, 0], uv[:, 1]
        if self.periodic_u:
            u = self.urange[0] + np.mod(u - self.urange[0], self.period_u)
        if self.periodic_v:
            v = self.vrange[0] + np.mod(v - self.vrange[0], self.period_v)
        iu, Nu = bspline_local(self.Uk, self.pu, u)
        iv, Nv = bspline_local(self.Vk, self.pv, v)
        if self._Cw is None:
            self._Cw = self.C * self.W[..., None]
        out = np.empty((len(uv), 3))
        den = np.empty(len(uv))
        au, av = np.arange(self.pu + 1), np.arange(self.pv + 1)
        for a in range(0, len(uv), 20000):                # bounded temporary size
            b = a + 20000
            I = (iu[a:b, None] + au)[:, :, None]
            J = (iv[a:b, None] + av)[:, None, :]
            out[a:b] = np.einsum("ti,tj,tijk->tk", Nu[a:b], Nv[a:b], self._Cw[I, J])
            den[a:b] = np.einsum("ti,tj,tij->t", Nu[a:b], Nv[a:b], self.W[I, J])
        return out / den[:, None]

    def _derivs(self, uv, h=1e-6):
        su, sv = self.period_u * h, self.period_v * h
        Pu = (self.eval(uv + [su, 0]) - self.eval(uv - [su, 0])) / (2 * su)
        Pv = (self.eval(uv + [0, sv]) - self.eval(uv - [0, sv])) / (2 * sv)
        return Pu, Pv

    def to_uv(self, P):
        _, j = self.tree.query(P)
        uv = self.guv[j].copy()
        lo = np.array([self.urange[0], self.vrange[0]])
        hi = np.array([self.urange[1], self.vrange[1]])
        for _ in range(6):                               # Gauss-Newton projection
            S = self.eval(uv)
            Pu, Pv = self._derivs(np.clip(uv, lo + 1e-9, hi - 1e-9))
            r = P - S
            a11, a12, a22 = (Pu * Pu).sum(1), (Pu * Pv).sum(1), (Pv * Pv).sum(1)
            b1, b2 = (Pu * r).sum(1), (Pv * r).sum(1)
            det = a11 * a22 - a12 ** 2
            ok = np.abs(det) > 1e-20
            du = np.where(ok, (a22 * b1 - a12 * b2) / np.where(ok, det, 1), 0)
            dv = np.where(ok, (a11 * b2 - a12 * b1) / np.where(ok, det, 1), 0)
            uv = np.clip(uv + np.stack([du, dv], 1), lo, hi)
        return uv

    def normal(self, uv):
        lo = np.array([self.urange[0], self.vrange[0]])
        hi = np.array([self.urange[1], self.vrange[1]])
        uv = np.array(uv, float)
        if self.periodic_u:
            uv[:, 0] = lo[0] + np.mod(uv[:, 0] - lo[0], self.period_u)
        if self.periodic_v:
            uv[:, 1] = lo[1] + np.mod(uv[:, 1] - lo[1], self.period_v)
        Pu, Pv = self._derivs(np.clip(uv, lo + 1e-5 * self.period_u, hi - 1e-5 * self.period_v))
        n = np.cross(Pu, Pv)
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-20)

    def steps(self, uv):
        # metric from the grid: average length per unit parameter
        g = self.gP.reshape(90, 90, 3)
        lu = np.linalg.norm(np.diff(g, axis=0), axis=2).sum(0).max() / self.period_u
        lv = np.linalg.norm(np.diff(g, axis=1), axis=2).sum(1).max() / self.period_v
        ext = max(np.ptp(uv[:, 0]) * lu, np.ptp(uv[:, 1]) * lv, 1e-6)
        # 20 steps across the face, but none under 0.25 mm: the knurl of a 3.6 mm heat insert is 578
        # tiny B-spline faces, and 20x20 each made 220 000 triangles of 0.01 mm (5 of the 8 million
        # static triangles of a printer, every collision check crawled through them)
        target = max(ext / 20, min(MIN_BSPLINE_STEP, ext / 2))
        du, dv = target / max(lu, 1e-12), target / max(lv, 1e-12)
        # and no facet turning more than BSPLINE_TURN: a cam's nose or any tight bend of a big face was cut
        # in ~12 mm chords, its facet normals 25 deg off the surface (contacts there were not found, and the
        # outline sagged a few tenths of a mm).  Never finer than MIN_BSPLINE_STEP all the same.
        for ax_, L_ in ((0, lu), (1, lv)):
            seg = np.diff(g, axis=ax_)
            seg = seg / np.maximum(np.linalg.norm(seg, axis=2, keepdims=True), 1e-12)
            cosang = np.clip(np.einsum("ijk,ijk->ij", *((seg[:-1], seg[1:]) if ax_ == 0 else (seg[:, :-1], seg[:, 1:]))), -1, 1)
            turn = float(np.arccos(cosang).sum(axis=ax_).max())          # total turning along this direction
            if turn > BSPLINE_TURN:
                per = self.period_u if ax_ == 0 else self.period_v
                d_ = max(per * BSPLINE_TURN / turn, MIN_BSPLINE_STEP / max(L_, 1e-12))
                if ax_ == 0:
                    du = min(du, d_)
                else:
                    dv = min(dv, d_)
        return du, dv


# ============================================================ face tessellation

def _densify(loop, max_step):
    """loop: (n,2) closed (first==last). Linear interpolation so every step <= max_step (in normalised space)."""
    out = [loop[:1]]
    for a, b in zip(loop[:-1], loop[1:]):
        n = int(np.ceil(np.linalg.norm(b - a) / max_step))
        if n > 1:
            t = np.linspace(0, 1, n + 1)[1:, None]
            out.append(a + (b - a) * t)
        else:
            out.append(b[None])
    return np.vstack(out)


def _inside_loops(C, nl, seam, U1, period_n):
    """Even-odd over all loops. Closed loops -> polygon. Seam loops (open curves spanning the
    periodic domain) -> polygon closed far below, i.e. 'curve is above the point'."""
    ins = np.zeros(len(C), bool)
    for L, s in zip(nl, seam):
        if s:
            if L[-1, 0] < L[0, 0]:
                L = L[::-1]
            pieces = [L + [k * period_n, 0] for k in (-1, 0, 1)]
            Q = np.vstack(pieces)
            Q = Q[np.concatenate([[True], np.diff(Q[:, 0]) > -1e-12])]
            lo = -1e6
            poly = np.vstack([[Q[0, 0], lo], Q, [Q[-1, 0], lo]])
        else:
            poly = L
        ins ^= Path(poly).contains_points(C)
    return ins


MAX_NORM = 2000.0


def tessellate_face(surf, loops3d, sense):
    """loops3d: list of (n,3) closed polylines. Returns (V (k,3), F (m,3)) or None."""
    # --- to parameter space, unwrap periodic directions
    loops = []
    for L in loops3d:
        uv = surf.to_uv(L)
        if surf.periodic_u:
            # points on a singular line (cone apex / pole) have undefined u: take neighbour value
            if surf.kind in ("cone", "sphere"):
                rr = np.linalg.norm(np.cross(L - surf.o, surf.ez), axis=1)
                bad = rr < 1e-7
                if bad.any() and (~bad).any():
                    idx = np.arange(len(uv))
                    uv[bad, 0] = np.interp(idx[bad], idx[~bad], uv[~bad, 0])
            uv[:, 0] = np.unwrap(uv[:, 0], period=surf.period_u)
        if surf.periodic_v:
            uv[:, 1] = np.unwrap(uv[:, 1], period=surf.period_v)
        loops.append(uv)
    allp = np.vstack(loops)
    du, dv = surf.steps(allp)
    pu, pv = np.ptp(allp[:, 0]), np.ptp(allp[:, 1])
    dv0 = dv
    du = min(du, max(pu, 1e-9) / 2) if pu > 0 else du      # never squash the domain to a line
    dv = min(dv, max(pv, 1e-9) / 2) if pv > 0 else dv
    if surf.periodic_u:
        du = min(du, surf.period_u / 8)
    S = np.array([du, dv])
    seam = [abs(L[-1, 0] - L[0, 0]) > surf.period_u * 0.5 for L in loops] if surf.periodic_u else [False] * len(loops)
    seam_v = [abs(L[-1, 1] - L[0, 1]) > surf.period_v * 0.5 for L in loops] if surf.periodic_v else [False] * len(loops)

    # bring every closed (non-seam) loop next to the first loop in u (and v)
    ref = loops[0].mean(0)
    for k, L in enumerate(loops):
        if surf.periodic_u and not seam[k]:
            L[:, 0] -= np.round((L[:, 0].mean() - ref[0]) / surf.period_u) * surf.period_u
        if surf.periodic_v and not seam_v[k]:
            L[:, 1] -= np.round((L[:, 1].mean() - ref[1]) / surf.period_v) * surf.period_v

    if any(seam_v):          # torus band closed in v: swap roles is rare, approximate by rejecting
        if sum(seam_v) % 2:
            return None
    # ---- domain in u
    n_seam = sum(seam)
    u0 = min(L[:, 0].min() for L in loops)
    if n_seam:
        u0 = min(L[:, 0].min() for L, s in zip(loops, seam) if s)
        u1 = u0 + surf.period_u
        if n_seam % 2 == 1:                        # cap: add the singular line as a boundary
            sv = surf.singular_v()
            if not sv:
                return None
            vm = np.mean(np.vstack(loops)[:, 1])
            vs = min(sv, key=lambda x: abs(x - vm))
            loops.append(np.array([[u0 - 1e-9, vs], [u1 + 1e-9, vs]]))
            seam.append(True)
            # the v step was fitted to the boundary alone: a hemisphere bounded by its equator has a v span
            # of rounding noise (1e-14 on a 0.85 µm sphere), and with that step the pole line here sat
            # 3e9 steps away (25 GB: v36.5 froze the computer).  Fit it to the span including the pole.
            if dv < dv0:
                pv2 = np.ptp(np.vstack(loops)[:, 1])
                S[1] = min(dv0, max(pv2, 1e-9) / 2)
    else:
        u1 = max(L[:, 0].max() for L in loops)

    # whatever the steps came out as, the face spans at most MAX_NORM steps each way (normal faces span
    # under ~100): the boundary samples, the interior grid and the seam lines all stay small
    span = np.array([u1 - u0, max(L[:, 1].max() for L in loops) - min(L[:, 1].min() for L in loops)])
    S = np.maximum(S, span / MAX_NORM)

    # normalised coordinates
    off = np.array([u0, min(L[:, 1].min() for L in loops)])
    nl = [(L - off) / S for L in loops]
    period_n = surf.period_u / S[0] if n_seam else None
    U1 = (u1 - u0) / S[0]

    # boundary samples (seam loops replicated across the domain)
    def build(nl):
        segs, pts = [], []
        for L, s in zip(nl, seam):
            reps = (-1, 0, 1) if s else (0,)
            for r in reps:
                Lr = L + [r * period_n, 0] if s else L
                segs.append(np.stack([Lr[:-1], Lr[1:]], 1))
                m = (Lr[:, 0] >= -1e-9) & (Lr[:, 0] <= U1 + 1e-9) if s else np.ones(len(Lr), bool)
                pts.append(Lr[m])
        return np.vstack(segs), np.vstack(pts)

    nl = [_densify(L, 1.0) if surf.kind != "plane" else L for L in nl]
    vmax = max(L[:, 1].max() for L in nl)
    vmin = min(L[:, 1].min() for L in nl)
    MAXIT = 5
    for it in range(MAXIT + 1):
        bl = []
        for L, s in zip(nl, seam):
            if s:
                for r in (-1, 0, 1):
                    Lr = L + [r * period_n, 0]
                    bl.append(Lr[(Lr[:, 0] >= -1e-9) & (Lr[:, 0] <= U1 + 1e-9)])
            else:
                bl.append(L)
        bpts = np.vstack(bl)
        extra = []
        if surf.kind != "plane":
            if U1 * (vmax - vmin) < 400000:         # size check before anything is allocated
                gu = np.arange(0.5, U1, 1.0)
                gv = np.arange(vmin + 0.5, vmax, 1.0)
            else:
                gu = gv = ()
            if len(gu) and len(gv) and len(gu) * len(gv) < 400000:
                G = np.stack(np.meshgrid(gu, gv, indexing="ij"), -1).reshape(-1, 2)
                d, _ = cKDTree(bpts).query(G)
                extra.append(G[d > 0.45])
        if n_seam:
            vv = np.arange(vmin, vmax + 1, 1.0) if surf.kind != "plane" else np.array([vmin, vmax])
            extra.append(np.stack([np.zeros_like(vv), vv], 1))
            extra.append(np.stack([np.full_like(vv, U1), vv], 1))
        P = np.unique(np.round(np.vstack([bpts] + extra), 9), axis=0)
        if len(P) < 3:
            return None
        try:
            T = Delaunay(P, qhull_options="Qbb Qc Qz Q12").simplices
        except Exception:
            try:
                T = Delaunay(P, qhull_options="QJ").simplices
            except Exception:
                return None
        if it == MAXIT or len(P) > 30000:
            break
        tree = cKDTree(P)
        N = len(P)
        e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
        ekey = np.unique(np.minimum(e[:, 0], e[:, 1]) * N + np.maximum(e[:, 0], e[:, 1]))
        changed = False
        new_nl = []
        for L, s in zip(nl, seam):
            _, ia = tree.query(L)
            a, b = ia[:-1], ia[1:]
            key = np.minimum(a, b) * N + np.maximum(a, b)
            miss = (a != b) & ~np.isin(key, ekey) & (np.linalg.norm(np.diff(L, axis=0), axis=1) > 0.02)
            if s:
                miss &= (L[:-1, 0] >= 0) & (L[:-1, 0] <= U1) & (L[1:, 0] >= 0) & (L[1:, 0] <= U1)
            if miss.any():
                changed = True
                mids = (L[:-1] + L[1:]) / 2
                out = np.empty((len(L) + miss.sum(), 2))
                pos = np.arange(len(L)) + np.concatenate([[0], np.cumsum(miss)])
                out[pos] = L
                out[(np.nonzero(miss)[0] + 1 + np.arange(miss.sum()))] = mids[miss]
                L = out
            new_nl.append(L)
        nl = new_nl
        if not changed:
            break
    C = P[T].mean(1)
    ok = _inside_loops(C, nl, seam, U1, period_n)
    if n_seam:
        ok &= (C[:, 0] >= 0) & (C[:, 0] <= U1)
    T = T[ok]
    if len(T) == 0:
        return None
    uv = P * S + off
    V = surf.eval(uv)
    # orientation
    Tv = V[T]
    n = np.cross(Tv[:, 1] - Tv[:, 0], Tv[:, 2] - Tv[:, 0])
    ns = surf.normal(uv[T].mean(1)) * (1 if sense else -1)
    flip = np.einsum("ij,ij->i", n, ns) < 0
    T[flip] = T[flip][:, [0, 2, 1]]
    return V, T


# ============================================================ STEP glue

SOLIDS = ("MANIFOLD_SOLID_BREP", "BREP_WITH_VOIDS")


class BrepMesher:
    def __init__(self, step):
        self.s = step
        self.edge_cache = {}
        self.stats = {"faces": 0, "failed": 0, "fail_kinds": {}}

    # ---------- curves
    def _bspline_curve(self, i):
        t, a = self.s.get(i)
        if t == "COMPLEX":
            b = a["B_SPLINE_CURVE"]
            k = a["B_SPLINE_CURVE_WITH_KNOTS"]
            p, ctrl = int(b[0]), b[1]
            mults, knots = k[0], k[1]
            W = np.array(a["RATIONAL_B_SPLINE_CURVE"][0], float) if "RATIONAL_B_SPLINE_CURVE" in a else None
        else:
            p, ctrl = int(a[1]), a[2]
            mults, knots = a[6], a[7]
            W = None
        C = np.array([self.s.point(c) for c in ctrl])
        U = expand_knots(mults, knots)
        W = np.ones(len(C)) if W is None else W
        n = int(min(max(24, 4 * len(C)), 160))
        tt = np.linspace(U[p], U[-p - 1], n)
        i0, N = bspline_local(U, p, tt)
        idx = i0[:, None] + np.arange(p + 1)
        Cw = C * W[:, None]
        return np.einsum("tj,tjk->tk", N, Cw[idx]) / np.einsum("tj,tj->t", N, W[idx])[:, None]

    def edge_polyline(self, ec):
        if ec in self.edge_cache:
            return self.edge_cache[ec]
        a = self.s.args(ec)
        p1 = self.s.point(self.s.args(a[1])[1])
        p2 = self.s.point(self.s.args(a[2])[1])
        cid, same = a[3], a[4] == ".T."
        ct = self.s.type(cid)
        if ct == "LINE":
            P = np.array([p1, p2])
        elif ct == "CIRCLE":
            ca = self.s.args(cid)
            M = self.s.placement(ca[1])
            r = self.s.length(ca[2])
            o, ex, ey = M[:3, 3], M[:3, 0], M[:3, 1]
            ang = lambda p: np.arctan2((p - o) @ ey, (p - o) @ ex)
            a1, a2 = ang(p1), ang(p2)
            if same:
                sw = (a2 - a1) % TWO_PI
            else:
                sw = -((a1 - a2) % TWO_PI)
            if abs(sw) < 1e-9 and np.linalg.norm(p1 - p2) < 1e-6 * max(r, 1):
                sw = TWO_PI if same else -TWO_PI
            n = max(2, int(np.ceil(abs(sw) / TWO_PI * _nseg(r))) + 1)
            th = a1 + np.linspace(0, sw, n)
            P = o + r * (np.cos(th)[:, None] * ex + np.sin(th)[:, None] * ey)
            P[0], P[-1] = p1, p2
        else:  # B-spline (simple or complex)
            try:
                Q = self._bspline_curve(cid)
                i1 = np.argmin(np.linalg.norm(Q - p1, axis=1))
                i2 = np.argmin(np.linalg.norm(Q - p2, axis=1))
                if not same:
                    Q = Q[::-1]
                    i1, i2 = len(Q) - 1 - i1, len(Q) - 1 - i2
                if np.linalg.norm(p1 - p2) < 1e-9:
                    P = Q
                elif i1 <= i2:
                    P = Q[i1:i2 + 1]
                else:
                    P = np.vstack([Q[i1:], Q[1:i2 + 1]])
                P = np.vstack([p1, P[1:-1], p2]) if len(P) >= 2 else np.array([p1, p2])
                P = _simplify(P, EDGE_TOL)
            except Exception:
                P = np.array([p1, p2])
        self.edge_cache[ec] = P
        return P

    def _curve_nurbs(self, cid):
        """a B-spline curve as (degree, control points, full knot vector, weights)"""
        t, a = self.s.get(cid)
        if t == "COMPLEX":
            b, k = a["B_SPLINE_CURVE"], a["B_SPLINE_CURVE_WITH_KNOTS"]
            p, ctrl, mults, knots = int(b[0]), b[1], k[0], k[1]
            W = np.array(a["RATIONAL_B_SPLINE_CURVE"][0], float) if "RATIONAL_B_SPLINE_CURVE" in a else None
        elif t == "B_SPLINE_CURVE_WITH_KNOTS":
            p, ctrl, mults, knots, W = int(a[1]), a[2], a[6], a[7], None
        else:
            raise NotImplementedError("swept " + t)
        C = np.array([self.s.point(c) for c in ctrl])
        return p, C, np.asarray(expand_knots(mults, knots), float), (np.ones(len(C)) if W is None else W)

    def _swept(self, t, a, loops):
        """SURFACE_OF_LINEAR_EXTRUSION / SURFACE_OF_REVOLUTION of a B-spline curve, written as the exact NURBS
        surface it is (CATIA writes these).  As in ISO 10303-42, u runs along the swept curve and v along the
        sweep, so the normal Su x Sv keeps the file's orientation."""
        p, C, U, Wc = self._curve_nurbs(a[1])
        uclosed = np.linalg.norm(C[0] - C[-1]) < 1e-9 * max(1.0, np.ptp(C, axis=0).max())
        if t == "SURFACE_OF_LINEAR_EXTRUSION":
            va = self.s.args(a[2])                       # VECTOR(name, direction, magnitude)
            d = self.s.direction(va[1])
            d = d / np.linalg.norm(d)
            P = np.vstack(loops) if loops else C
            h = (P - C[0]) @ d
            v0, v1 = h.min() - 1.0, h.max() + 1.0          # the face's own extent along the sweep, as v
            ctrl = np.stack([C + v0 * d, C + v1 * d], 1)
            Vk = np.array([v0, v0, v1, v1])
            return BSplineSurf(p, 1, ctrl, U, Vk, np.stack([Wc, Wc], 1), uclosed, False)
        ax = self.s.args(a[2])                           # AXIS1_PLACEMENT(name, location, axis)
        o = self.s.point(ax[1])
        z = self.s.direction(ax[2]) if ax[2] else np.array([0, 0, 1.0])
        z = z / np.linalg.norm(z)
        c = o + ((C - o) @ z)[:, None] * z               # foot of each control point on the axis
        r = C - c
        e2 = np.cross(z, r)
        th = np.arange(9) * np.pi / 4
        wk = np.where(np.arange(9) % 2, np.cos(np.pi / 4), 1.0)
        sc = np.where(np.arange(9) % 2, 1 / np.cos(np.pi / 4), 1.0)
        ctrl = c[:, None] + (np.cos(th) * sc)[None, :, None] * r[:, None] + (np.sin(th) * sc)[None, :, None] * e2[:, None]
        Vk = np.array([0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 4], float) / 4
        return BSplineSurf(p, 2, ctrl, U, Vk, Wc[:, None] * wk[None], uclosed, True)

    # ---------- surfaces
    def surface(self, sid, loops=None):
        t, a = self.s.get(sid)
        if t in ("SURFACE_OF_LINEAR_EXTRUSION", "SURFACE_OF_REVOLUTION"):
            return self._swept(t, a, loops)
        if t == "PLANE":
            return Plane(self.s.placement(a[1]))
        if t == "CYLINDRICAL_SURFACE":
            return Cylinder(self.s.placement(a[1]), self.s.length(a[2]))
        if t == "CONICAL_SURFACE":                       # radius, semi-angle (an angle: not scaled)
            return Cone(self.s.placement(a[1]), self.s.length(a[2]), float(a[3]))
        if t == "SPHERICAL_SURFACE":
            return Sphere(self.s.placement(a[1]), self.s.length(a[2]))
        if t == "TOROIDAL_SURFACE":
            return Torus(self.s.placement(a[1]), self.s.length(a[2]), self.s.length(a[3]))
        if t == "B_SPLINE_SURFACE_WITH_KNOTS":
            pu, pv, ctrl = int(a[1]), int(a[2]), a[3]
            C = np.array([[self.s.point(c) for c in row] for row in ctrl])
            return BSplineSurf(pu, pv, C, expand_knots(a[8], a[10]), expand_knots(a[9], a[11]),
                               None, a[5] == ".T.", a[6] == ".T.")
        if t == "COMPLEX" and "B_SPLINE_SURFACE" in a:
            b, k = a["B_SPLINE_SURFACE"], a["B_SPLINE_SURFACE_WITH_KNOTS"]
            C = np.array([[self.s.point(c) for c in row] for row in b[2]])
            W = np.array(a["RATIONAL_B_SPLINE_SURFACE"][0], float) if "RATIONAL_B_SPLINE_SURFACE" in a else None
            return BSplineSurf(int(b[0]), int(b[1]), C, expand_knots(k[0], k[2]), expand_knots(k[1], k[3]),
                               W, b[4] == ".T.", b[5] == ".T.")
        raise NotImplementedError(t)

    # ---------- faces / solids
    def face(self, fid):
        a = self.s.args(fid)
        bounds, sid, sense = a[1], a[2], a[3] == ".T."
        loops = []
        for b in bounds:
            loop_id = self.s.args(b)[1]
            pts = []
            for oe in self.s.args(loop_id)[1]:
                oa = self.s.args(oe)
                P = self.edge_polyline(oa[3])
                if oa[4] != ".T.":
                    P = P[::-1]
                pts.append(P if not pts else P[1:])
            L = np.vstack(pts)
            if np.linalg.norm(L[0] - L[-1]) > 1e-6:
                L = np.vstack([L, L[:1]])
            loops.append(L)
        surf = self.surface(sid, loops)
        return surf, tessellate_face(surf, loops, sense), sense

    def solid_mesh(self, brep_id):
        shell = self.s.args(brep_id)[1]
        Vs, Fs, off, surfs = [], [], 0, []
        for fid in self.s.args(shell)[1]:
            self.stats["faces"] += 1
            try:
                surf, res, sense = self.face(fid)
            except Exception as e:  # noqa
                res, surf = None, None
                self.stats["fail_kinds"][type(e).__name__] = self.stats["fail_kinds"].get(type(e).__name__, 0) + 1
            if res is None:
                self.stats["failed"] += 1
                k = surf.kind if surf is not None else "error"
                self.stats["fail_kinds"][k] = self.stats["fail_kinds"].get(k, 0) + 1
                continue
            V, F = res
            Vs.append(V)
            Fs.append(F + off)
            off += len(V)
            info = {"kind": surf.kind, "sense": sense, "ntri": len(F), "fid": fid, "solid": brep_id}
            if surf.kind in ("plane", "cylinder", "cone", "sphere", "torus"):
                info.update(o=surf.o.copy(), ez=surf.ez.copy())
                for k in ("r", "R"):
                    if hasattr(surf, k):
                        info[k] = getattr(surf, k)
            elif surf.kind == "bspline" and np.linalg.norm(np.ptp(V.reshape(-1, 3), axis=0)) > BSPLINE_KEEP:
                # the exact surface of a big free-form face (a cam's outline is followed on it, see cams.py);
                # small ones (knurls, fillets, a printer has thousands) are not kept
                info["bs"] = dict(pu=surf.pu, pv=surf.pv, C=surf.C.astype(np.float32), Uk=np.asarray(surf.Uk, float),
                                  Vk=np.asarray(surf.Vk, float), W=surf.W.astype(np.float32),
                                  pc=(surf.periodic_u, surf.periodic_v))
            surfs.append(info)
        if not Vs:
            return None
        return np.vstack(Vs), np.vstack(Fs), surfs

    def rep_mesh(self, rep_id):
        """All MANIFOLD_SOLID_BREPs in an ADVANCED_BREP_SHAPE_REPRESENTATION, merged."""
        items = self.s.args(rep_id)[1]
        Vs, Fs, off, surfs = [], [], 0, []
        for it in items:
            if self.s.type(it) not in SOLIDS:         # a brep with voids: its outer shell (voids are inside)
                continue
            r = self.solid_mesh(it)
            if r is None:
                continue
            V, F, sf = r
            Vs.append(V)
            Fs.append(F + off)
            off += len(V)
            surfs += sf
        if not Vs:
            return None
        return np.vstack(Vs), np.vstack(Fs), surfs

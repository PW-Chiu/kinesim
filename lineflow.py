"""Workpieces running along a production line (bottles on a filling line).

From the finished analysis (assessment.pkl) and the workpieces drawn in the model:

1. carriers: the workpiece drawn most often (bottles), the riders sitting on them (caps), the direction
   "up" (their axis) and the route: the bottles lined up on the conveyor, joined in order (a minimum
   spanning tree's longest path), stretched to the ends of the conveyor under them.  The flow goes from
   the bare bottles to the capped ones (when there are caps).
2. the route is a tube: a bottle (with its cap after the capping station) swept along it.  A fixed part
   reaching into the tube is something the bottles run into.
3. stations: every cylinder whose moving parts reach into the tube at one end of its stroke and leave it
   at the other.  Next to each other they form a station: thin ones between two drawn bottles are
   gates (the one downstream stops the bottles, the one upstream holds the next ones back), the others
   work on the bottles drawn there (clamp, press, gripper; a rotary unit riding on one of them turns
   after it is down).  The bottles drawn between the gates are the places the bottles stop at.
4. the run: bottles fed at the drawn spacing at an assumed conveyor speed, every station going through
   fill -> hold -> work -> release.  Every step checks the bottles against the cylinders where they are
   (a bottle held up by a cylinder it should not meet, a cylinder closing on a bottle) and the cylinders
   of a station against each other.

Times (conveyor speed, cylinder strokes, dwell) are assumptions, stated in the result."""
import collections
import os
import pickle

import numpy as np

SPEED = 150.0          # mm/s conveyor (assumed)
T_STROKE = 0.5         # s per cylinder stroke (assumed)
T_TURN = 1.0           # s per turn of a rotary unit (assumed)
T_DWELL = 1.0          # s of work at a station once everything is closed (assumed)
DT = 0.05              # s simulation step
FRAME_DT = 0.2         # s between stored frames
TOL_FIXED = 1.0        # mm a fixed part may reach into a bottle (drawing tolerance, guide rails hugging it)
TOL_ACT = 1.0          # mm a cylinder may press into a bottle it works on
N_OUT = 6              # bottles through the whole line before the run stops
T_MAX = 240.0


def _rod(k, a):
    k = np.asarray(k, float) / np.linalg.norm(k)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def _samples(T, h, seed=0):
    from kinesim import sample_surface
    if not len(T):
        return np.zeros((0, 3))
    P, _, _ = sample_surface(T, h, np.random.default_rng(seed))
    return np.vstack([P, T.reshape(-1, 3)])


# ------------------------------------------------------------------ carriers and route
class Route:
    def __init__(self, pts2, e1, e2, up, o, h0):
        self.q = np.asarray(pts2, float)               # 2D polyline in the conveyor plane
        self.e1, self.e2, self.up, self.o, self.h0 = e1, e2, up, o, h0
        seg = np.diff(self.q, axis=0)
        self.len = np.linalg.norm(seg, axis=1)
        keep = self.len > 1e-6
        self.q = np.vstack([self.q[:1], self.q[1:][keep]])
        seg = np.diff(self.q, axis=0)
        self.len = np.linalg.norm(seg, axis=1)
        self.t = seg / self.len[:, None]
        self.s0 = np.r_[0.0, np.cumsum(self.len)]
        self.total = float(self.s0[-1])

    def to2(self, X):
        Y = np.asarray(X, float) - self.o
        return np.stack([Y @ self.e1, Y @ self.e2], -1), Y @ self.up - self.h0

    def project(self, X):
        """(s along the route, signed side offset, height above the conveyor) of world points"""
        try:
            import native
            nat = native.core
        except Exception:
            nat = None
        X_ = np.asarray(X, float)
        if nat is not None and getattr(nat, "_fma", False) and hasattr(nat, "route_project") and X_.ndim == 2 \
                and len(self.len):
            # the same numbers from Rust (rust/ks_core/src/route.rs)
            f = lambda a: np.ascontiguousarray(a, np.float64)
            return nat.route_project(f(X_), f(self.o), f(self.e1), f(self.e2), f(self.up), float(self.h0),
                                     f(self.q), f(self.t), f(self.len), f(self.s0))
        Q, h = self.to2(X)
        n = len(Q)
        s = np.zeros(n); d = np.full(n, np.inf)
        for a in range(0, n, 20000):
            B = Q[a:a + 20000]
            rel = B[:, None, :] - self.q[None, :-1, :]
            tt = np.clip(np.einsum("nsk,sk->ns", rel, self.t), 0, self.len[None, :])
            foot = self.q[None, :-1, :] + tt[..., None] * self.t[None]
            off = B[:, None, :] - foot
            dist = np.linalg.norm(off, axis=2)
            k = dist.argmin(1)
            r = np.arange(len(B))
            s[a:a + 20000] = self.s0[k] + tt[r, k]
            cr = self.t[k, 0] * off[r, k, 1] - self.t[k, 1] * off[r, k, 0]
            d[a:a + 20000] = np.sign(cr) * dist[r, k]
        return s, d, h

    def at(self, s):
        """world point on the conveyor surface at route position s, and the travel direction there"""
        s = float(np.clip(s, 0, self.total))
        k = int(np.clip(np.searchsorted(self.s0, s, side="right") - 1, 0, len(self.len) - 1))
        p2 = self.q[k] + self.t[k] * (s - self.s0[k])
        w = self.o + p2[0] * self.e1 + p2[1] * self.e2 + self.h0 * self.up
        return w, self.t[k, 0] * self.e1 + self.t[k, 1] * self.e2

    def trimmed(self, a, b):
        """the route between positions a and b"""
        pa, pb = self.at2(a), self.at2(b)
        inner = [self.q[k] for k in range(len(self.q)) if a < self.s0[k] < b]
        return Route(np.vstack([pa] + inner + [pb]), self.e1, self.e2, self.up, self.o, self.h0)

    def at2(self, s):
        s = float(np.clip(s, 0, self.total))
        k = int(np.clip(np.searchsorted(self.s0, s, side="right") - 1, 0, len(self.len) - 1))
        return self.q[k] + self.t[k] * (s - self.s0[k])

    def world(self):
        return [list(map(float, self.o + p[0] * self.e1 + p[1] * self.e2 + self.h0 * self.up)) for p in self.q]


def _dp(P, tol):
    """Douglas-Peucker on a 2D polyline"""
    if len(P) < 3:
        return P
    a, b = P[0], P[-1]
    ab = b - a
    L = np.linalg.norm(ab)
    if L < 1e-9:
        dist = np.linalg.norm(P - a, axis=1)
    else:
        dist = np.abs(ab[0] * (P[:, 1] - a[1]) - ab[1] * (P[:, 0] - a[0])) / L
    k = int(dist.argmax())
    if dist[k] <= tol:
        return np.array([a, b])
    return np.vstack([_dp(P[:k + 1], tol)[:-1], _dp(P[k:], tol)])


def carriers(L, res, wp):
    """the carrier workpieces (most often drawn identical workpiece), their axis 'up' and the riders on them"""
    N = len(L.inst)
    byrep = collections.defaultdict(list)
    for i in range(N):
        if wp.search(L.names[i]):
            byrep[(L.inst[i][2], L.names[i])].append(i)
    if not byrep:
        return None
    key, idx = max(byrep.items(), key=lambda kv: len(kv[1]))
    if len(idx) < 3:
        return None
    V = L.world_tris(idx[0]).reshape(-1, 3)
    c = V.mean(0)
    w, U = np.linalg.eigh(np.cov((V - c).T))
    # the axis of a round workpiece: the eigenvalue unlike the other two
    k = int(np.argmax([abs(w[i] - np.mean([w[j] for j in range(3) if j != i])) for i in range(3)]))
    up = U[:, k]
    ax = int(np.argmax(np.abs(up)))
    if abs(up[ax]) > np.cos(np.radians(1.0)):     # drawn along a CAD axis: take it exactly (a tilt of 0.1 deg
        up = np.eye(3)[ax] * np.sign(up[ax])      # sinks the conveyor 6 mm into the bottles over 3.6 m)
    a = (V - c) @ up
    rad = np.linalg.norm((V - c) - np.outer(a, up), axis=1)
    top, bot = rad[a > a.max() - 0.2 * np.ptp(a)].max(), rad[a < a.min() + 0.2 * np.ptp(a)].max()
    others = [i for i in range(N) if wp.search(L.names[i]) and i not in set(idx)]
    if others:                                    # riders sit on top
        ca = np.array([(L.lo[i] + L.hi[i]) / 2 for i in others])
        if np.median((ca - c) @ up) < 0:
            up = -up
    elif top > bot:                               # the narrow end (a neck) is the top
        up = -up
    return dict(idx=idx, up=up, others=others)


def build_route(L, res, car, log=print):
    idx, up = car["idx"], car["up"]
    e1 = np.cross(up, [1.0, 0, 0]) if abs(up[0]) < 0.9 else np.cross(up, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(up, e1)
    o = np.zeros(3)
    C, B = [], []
    for i in idx:
        V = L.world_tris(i).reshape(-1, 3)
        h = V @ up
        C.append(V[h < h.min() + 0.25 * np.ptp(h)].mean(0))     # the bottom: the axis there
        B.append(h.min())
    C = np.array(C)
    h0 = float(np.median(B))
    Q = np.stack([C @ e1, C @ e2], 1)
    # minimum spanning tree, its longest path
    from scipy.sparse.csgraph import minimum_spanning_tree, shortest_path
    Dm = np.linalg.norm(Q[:, None] - Q[None], axis=2)
    T = minimum_spanning_tree(Dm)
    T = T + T.T
    d0 = shortest_path(T, indices=0, directed=False)
    a = int(np.argmax(d0))
    da, pred = shortest_path(T, indices=a, directed=False, return_predecessors=True)
    b = int(np.argmax(da))
    chain = [b]
    while chain[-1] != a:
        chain.append(int(pred[chain[-1]]))
    chain = chain[::-1]
    # flow: from the bare carriers to the ones with a rider
    rider = {}
    for k, i in enumerate(idx):
        for j in car["others"]:
            cj = (L.lo[j] + L.hi[j]) / 2
            rel = cj - C[k]
            if np.linalg.norm(rel - (rel @ up) * up) < 0.5 * np.linalg.norm(L.hi[i] - L.lo[i]) and 0 < rel @ up:
                if np.all(L.lo[j] <= L.hi[i] + 30) and np.all(L.hi[j] >= L.lo[i] - 30):
                    rider.setdefault(k, j)
    capped = [n for n, k in enumerate(chain) if k in rider]
    direction_known = bool(capped) and len(capped) < len(chain)
    if direction_known and np.mean(capped) < (len(chain) - 1) / 2:
        chain = chain[::-1]
    if FORCE_REVERSE is not None:              # the user chose the other end (flow_dir.json)
        if FORCE_REVERSE:
            chain = chain[::-1]
        direction_known = True
    P = Q[chain]
    P = _dp(P, 2.0)
    # stretch both ends to the end of the conveyor under the carriers
    sup = set()
    for (i, j) in res:
        for x, y in ((i, j), (j, i)):
            if x in set(idx) and y < len(L.inst) and not y in set(idx) and y not in set(car["others"]):
                sup.add(y)
    if sup:
        lo = np.min([L.lo[s] for s in sup], 0); hi = np.max([L.hi[s] for s in sup], 0)
        ends = []
        for p, q in ((P[0], P[1]), (P[-1], P[-2])):
            dirn = (p - q) / np.linalg.norm(p - q)
            w = o + p[0] * e1 + p[1] * e2 + h0 * up
            dw = dirn[0] * e1 + dirn[1] * e2
            with np.errstate(divide="ignore"):
                tx = np.where(dw > 1e-9, (hi - w) / dw, np.where(dw < -1e-9, (lo - w) / dw, np.inf))
            ext = float(np.clip(np.min(tx), 0, 3000))
            ends.append(p + dirn * ext)
        P = np.vstack([ends[0], P, ends[1]])
    R = Route(P, e1, e2, up, o, h0)
    s_car, _, _ = R.project(C)
    order = [idx[k] for k in chain]
    return R, dict(carriers=order, s={idx[k]: float(s_car[k]) for k in range(len(idx))},
                   rider={idx[k]: j for k, j in rider.items()}, direction_known=direction_known)


def profile(L, R, inst, extra=()):
    """radius of the workpiece (and riders) by height above the conveyor, 1 mm bins"""
    V = _samples(L.world_tris(inst), 1.5, 3)
    s, d, h = R.project(V)
    c_s = np.median(s)
    rad = np.hypot(s - c_s, d)
    pts = [(h, rad)]
    for j in extra:
        W = _samples(L.world_tris(j), 1.0, 4)
        s2, d2, h2 = R.project(W)
        pts.append((h2, np.hypot(s2 - c_s, d2)))
    H = int(np.ceil(max(x[0].max() for x in pts))) + 1
    r = np.zeros(H + 1)
    for hh, rr in pts:
        k = np.clip(np.round(hh).astype(int), 0, H)
        np.maximum.at(r, k, rr)
    for i in range(1, H):                        # bins left empty by the sampling
        if r[i] == 0:
            r[i] = max(r[i - 1], r[i + 1])
    return r


# ------------------------------------------------------------------ actuators
class Act:
    """a cylinder / rotary unit from the analysis, posed anywhere on its axis"""

    def __init__(self, L, k, rec, wp):
        self.k, self.rec = k, rec
        self.kind = rec.get("kind")
        self.moving = [int(g) for g in rec.get("moving", [])]
        self.groups = {int(g): [int(x) for x in v] for g, v in rec["groups"].items()}
        self.insts = [x for g in self.moving for x in self.groups.get(g, []) if not wp.search(L.names[x])]
        self.axis = np.asarray(rec["axis"], float)
        self.axis /= np.linalg.norm(self.axis)
        self.pivot = np.asarray(rec["pivot"], float)
        tr = rec.get("track") or []
        self.unit = {}
        # per moving group: translation per mm (P) or turning sense (R), read from the stored track
        if self.kind == "P":
            s_, P_ = max(tr, key=lambda f: abs(f[0]))
            for g in self.moving:
                t = np.asarray(P_[g][1], float) if g in P_ else self.axis * s_
                self.unit[g] = t / s_ if abs(s_) > 1e-9 else self.axis
        else:
            f = min(tr, key=lambda f: abs(abs(f[0]) - 90)) if tr else None
            for g in self.moving:
                sgn = 1.0
                if f is not None and g in f[1]:
                    Rm = np.asarray(f[1][g][0], float).reshape(3, 3)
                    w = np.array([Rm[2, 1] - Rm[1, 2], Rm[0, 2] - Rm[2, 0], Rm[1, 0] - Rm[0, 1]])
                    sgn = 1.0 if (w @ self.axis) * np.sign(f[0] or 1) >= 0 else -1.0
                self.unit[g] = sgn
        self.lo, self.hi = float(rec.get("minus") or 0), float(rec.get("plus") or 0)
        st = rec.get("tested") or ""
        import re
        m = re.search(r"±(\d+(?:\.\d+)?)", st)
        self.stroke = float(m.group(1)) if m and self.kind == "P" else None     # "±40 mm" is the whole stroke
        self.parent = None
        self.children = []
        self.pts = {}                                   # group -> sampled points in the drawn pose
        for g in self.moving:
            xs = [x for x in self.groups.get(g, []) if not wp.search(L.names[x])]
            if xs:
                self.pts[g] = _samples(np.concatenate([L.world_tris(x) for x in xs]), 2.5, 11 + g)
        self.name = rec.get("parts") or rec.get("driver") or f"#{k}"

    def pose(self, g, v):
        """(R, t) of moving group g at position v (mm or degrees)"""
        if self.kind == "P":
            return np.eye(3), self.unit[g] * v
        Rm = _rod(self.axis, np.radians(v) * self.unit[g])
        return Rm, self.pivot - Rm @ self.pivot


def _compose(A, B):
    """A after B: x -> A(B(x))"""
    return A[0] @ B[0], A[0] @ B[1] + A[1]


class Scene:
    """all actuator groups posed together (parents before children), projected onto the route"""

    def __init__(self, R, acts, prof):
        self.R, self.acts = R, acts
        self.rmax, self.H = float(prof.max()) + 1.0, len(prof)
        self.order = sorted(acts, key=lambda a: a.parent is not None)
        self.owner = {}
        for a in self.order:
            for g in a.moving:
                self.owner[g] = a                     # the child wins: it is the one turning the group
        self.base = {}
        for a in acts:
            for g, P in a.pts.items():
                self.base.setdefault(g, P)
        self.cache = {}

    def poses(self, vals):
        out = {}
        for a in self.order:
            v = vals.get(a.k, a.rest)
            for g in a.moving:
                T = a.pose(g, v)
                out[g] = _compose(out[g], T) if g in out else T
        return out

    def projected(self, vals):
        """route coordinates of every actuator group's points at these positions (cached by rounded pose)"""
        P = self.poses(vals)
        out = {}
        for g, X in self.base.items():
            Rm, t = P.get(g, (np.eye(3), np.zeros(3)))
            key = (g, tuple(np.round(Rm, 4).ravel()), tuple(np.round(t, 2)))
            if key not in self.cache:
                from mechanism import xform
                s, d, h = self.R.project(xform(X, Rm, t))
                near = (np.abs(d) < self.rmax) & (h > 0) & (h < self.H)      # only what can reach a workpiece
                s, d, h = s[near], d[near], h[near]
                o = np.argsort(s)
                self.cache[key] = (s[o], d[o], h[o])
            out[g] = self.cache[key]
        return out


def depth_at(sdh, s_b, prof):
    """how far the points reach into a workpiece standing at route position s_b"""
    s, d, h = sdh
    rmax = prof.max()
    if not len(s) or s_b < s[0] - rmax or s_b > s[-1] + rmax:
        return -np.inf
    a, b = np.searchsorted(s, s_b - rmax), np.searchsorted(s, s_b + rmax)
    if b <= a:
        return -np.inf
    hh = np.round(h[a:b]).astype(int)
    ok = (hh >= 1) & (hh < len(prof) - 1)
    if not ok.any():
        return -np.inf
    r = prof[hh[ok]]
    return float((r - np.hypot(s[a:b][ok] - s_b, d[a:b][ok])).max())


def tube_depth(sdh, prof):
    """per point: how far it reaches into a workpiece centred on it along the route"""
    s, d, h = sdh
    hh = np.round(h).astype(int)
    ok = (hh >= 1) & (hh < len(prof) - 1)
    out = np.full(len(s), -np.inf)
    out[ok] = prof[hh[ok]] - np.abs(d[ok])
    return out


# ------------------------------------------------------------------ main
def analyse(L, A, res, recs, wp, log=print):
    car = carriers(L, res, wp)
    if car is None:
        return None
    R, info = build_route(L, res, car, log)
    cars = info["carriers"]
    s_of = info["s"]
    D = 2 * float(profile(L, R, cars[0]).max())
    capped = [c for c in cars if c in info["rider"]]
    tmpl = cars[0] if not (set(cars) - set(capped)) else next(c for c in cars if c not in info["rider"])
    prof0 = profile(L, R, tmpl)
    cap_t = capped[0] if capped else None
    prof1 = profile(L, R, cap_t, [info["rider"][cap_t]]) if cap_t is not None else prof0
    n = max(len(prof0), len(prof1))
    prof0 = np.pad(prof0, (0, n - len(prof0)))
    prof1 = np.pad(prof1, (0, n - len(prof1)))
    # 1 mm either way in height: a face resting on the cap top is a touch, not the cap's radius deep
    from scipy.ndimage import minimum_filter1d
    prof0, prof1 = minimum_filter1d(prof0, 3), minimum_filter1d(prof1, 3)
    log(f"workpiece route: {len(cars)} {L.names[tmpl][:20]} along {R.total:.0f} mm, diameter {D:.0f} mm"
        + ("" if info["direction_known"] else " (direction assumed)"))

    s_cap = min((s_of[c] for c in capped), default=None)
    # ---- fixed parts reaching into the tube
    moving_insts = set()
    for r in recs:
        for g in r.get("moving", []):
            moving_insts |= set(int(x) for x in r["groups"].get(g, r["groups"].get(str(g), [])))
    wps = set(cars) | set(car["others"]) | {i for i in range(len(L.inst)) if wp.search(L.names[i])}
    lo_t = np.min([R.at(s)[0] for s in np.linspace(0, R.total, 50)], 0) - D - 400
    hi_t = np.max([R.at(s)[0] for s in np.linspace(0, R.total, 50)], 0) + D + 400
    obstacles = []
    for i in range(len(L.inst)):
        if i in wps or i in moving_insts or np.any(L.lo[i] > hi_t) or np.any(L.hi[i] < lo_t):
            continue
        T = L.world_tris(i)
        m = np.all(T.max(1) >= lo_t, 1) & np.all(T.min(1) <= hi_t, 1)
        if not m.any():
            continue
        X = _samples(T[m], 2.0, i)
        s, d, h = R.project(X)
        near = np.abs(d) < D
        if not near.any():
            continue
        sdh = (s[near], d[near], h[near])
        td0 = tube_depth(sdh, prof0)
        # with its cap only from the first workpiece drawn capped on: deepest reach of a capped workpiece
        # standing at or after that place
        sc = s_cap if s_cap is not None else np.inf
        hh = np.clip(np.round(sdh[2]).astype(int), 0, len(prof1) - 1)
        okh = (sdh[2] >= 1) & (sdh[2] < len(prof1) - 1)
        td1 = np.where(okh, prof1[hh] - np.hypot(np.maximum(sc - sdh[0], 0.0), sdh[1]), -np.inf)
        td = np.maximum(td0, td1)
        bad = td > TOL_FIXED
        if bad.any():
            ss, dd, d0 = sdh[0][bad], td[bad], td0[bad]
            o = np.argsort(ss)
            ss, dd, d0 = ss[o], dd[o], d0[o]
            cut = np.nonzero(np.diff(ss) > D)[0] + 1            # separate places along the route
            for a_, b_ in zip(np.r_[0, cut], np.r_[cut, len(ss)]):
                obstacles.append(dict(inst=i, name=L.names[i], s0=float(ss[a_]), s1=float(ss[b_ - 1]),
                                      depth=float(dd[a_:b_].max()), cap_only=bool((d0[a_:b_] <= TOL_FIXED).all())))
    # the route was stretched to the end of the conveyor's box: cut it where it runs into something fixed
    # beyond the first / last drawn workpiece (an end plate, a return lane that stops short)
    s_first, s_last = min(s_of.values()), max(s_of.values())
    cut0 = max([o["s1"] + 0.5 * D for o in obstacles if o["s0"] < s_first - 0.5 * D] + [0.0])
    cut1 = min([o["s0"] - 0.5 * D for o in obstacles if o["s1"] > s_last + 0.5 * D] + [R.total])
    cut0, cut1 = min(cut0, s_first), max(cut1, s_last)
    if cut0 > 0 or cut1 < R.total:
        R = R.trimmed(cut0, cut1)
        s_of = {c: v - cut0 for c, v in s_of.items()}
        info["s"] = s_of
        kept = []
        for o in obstacles:
            o["s0"], o["s1"] = o["s0"] - cut0, o["s1"] - cut0
            if o["s1"] > 0 and o["s0"] < R.total:
                o["s0"], o["s1"] = max(o["s0"], 0.0), min(o["s1"], R.total)
                kept.append(o)
        # an obstacle only at the very ends was the reason for the cut
        obstacles = [o for o in kept if not (o["s1"] <= 0.5 * D + 1 or o["s0"] >= R.total - 0.5 * D - 1)]
    for o in obstacles:
        log(f"  fixed part in the way: {o['name'][:30]} at {o['s0']:.0f}..{o['s1']:.0f} mm, {o['depth']:.1f} mm deep")

    # ---- actuators reaching into the tube
    acts = []
    for k, r in enumerate(recs):
        if r.get("kind") not in ("P", "R") or not r.get("track") or not r.get("moving") or r.get("status") in ("error", "locked"):
            continue
        try:
            a = Act(L, k, r, wp)
        except Exception:
            continue
        if a.pts:
            acts.append(a)
    for a in acts:                       # rides on another actuator: every moving group of a is moved by b too
        cands = [b for b in acts if b is not a and set(a.moving) <= set(b.moving) and len(b.moving) >= len(a.moving)
                 and b.insts and set(a.insts) < set(b.insts)]
        if cands:
            a.parent = min(cands, key=lambda b: len(b.insts))
            a.parent.children.append(a)
    for a in acts:
        a.rest = 0.0
    scene = Scene(R, acts, np.maximum(prof0, prof1))
    stations_acts = []
    for a in acts:
        if a.kind == "P":
            lo, hi = a.lo, a.hi
            if a.stroke and hi - lo < a.stroke - 0.5:
                # held by a workpiece: the rest of the stroke lies the other way
                ext = a.stroke - (hi - lo)
                cand = [lo, hi, lo - ext, hi + ext]
            else:
                cand = [lo, hi]
            if a.stroke and hi - lo >= a.stroke - 0.5:
                # nothing stopped the sweep, so the range was centred on the drawn pose: the drawn pose may just
                # as well be one end of the stroke
                cand += [-a.stroke, a.stroke]
        else:
            cand = [0.0, 90.0, 180.0, 270.0]
        dep = {}
        for v in cand:
            vals = {b.k: b.rest for b in acts}
            vals[a.k] = v
            if a.parent is not None:
                vals[a.parent.k] = a.parent.engaged if hasattr(a.parent, "engaged") else a.parent.rest
            P = scene.projected(vals)
            dd = [tube_depth(P[g], prof1 if a.kind == "R" else np.maximum(prof0, prof1)) for g in a.moving if g in P]
            dep[v] = max((x.max() for x in dd if len(x)), default=-np.inf)
        a.dep = dep
        if a.kind == "R":
            continue
        ends = [v for v in cand]
        a.clear = min(ends, key=lambda v: (dep[v] > TOL_ACT, dep[v], -abs(v)))
        a.engaged = max([lo, hi], key=lambda v: dep[v])
        a.estimated_clear = a.clear not in (a.lo, a.hi)
    for a in acts:
        if a.kind == "R":
            a.clear = 0.0
            a.engaged = 360.0
            a.estimated_clear = False
        a.rest = a.clear
    issues = []
    for a in acts:
        # reaches into the workpieces at one end, or comes down onto them (a press resting on the cap)
        touches = a.kind == "P" and a.dep[a.engaged] > -1.0 and a.dep[a.engaged] - a.dep[a.clear] > 5.0
        if a.kind == "P" and (a.dep[a.engaged] > TOL_ACT or touches):
            stations_acts.append(a)
            if a.dep[a.clear] > TOL_ACT:
                issues.append(dict(kind="blocks", act=a.k, name=a.name, depth=float(a.dep[a.clear]),
                                   text=f"{a.name[:30]} 收回後仍伸進瓶子通道 {a.dep[a.clear]:.1f} mm"))
    for a in acts:
        if a.kind == "R" and a.parent in stations_acts:
            stations_acts.append(a)
    if not stations_acts:
        log("  no cylinder reaches the bottles")
    # ---- stations
    up = R.up
    info_s = {}
    for a in stations_acts:
        vals = {b.k: b.rest for b in acts}
        vals[a.k] = a.engaged
        if a.parent is not None:
            vals[a.parent.k] = a.parent.engaged
        P = scene.projected(vals)
        ss = []
        for g in a.moving:
            if g in P:
                td = tube_depth(P[g], np.maximum(prof0, prof1))
                ss.append(P[g][0][td > min(TOL_ACT, a.dep.get(a.engaged, TOL_ACT + 1) - 0.5)])
        ss = np.concatenate(ss) if ss else np.zeros(0)
        if not len(ss):
            ss = np.array([s_of.get(cars[0], 0.0)])
        info_s[a.k] = (float(ss.min()), float(ss.max()))
        a.span = info_s[a.k]
        vertical = a.kind == "R" or abs(a.axis @ up) > 0.7
        width = a.span[1] - a.span[0]
        mid = 0.5 * (a.span[0] + a.span[1])
        near = min((abs(s_of[c] - mid) for c in cars), default=1e9)
        a.role = "work" if (vertical or width > 1.2 * D or near < 0.3 * D or a.parent is not None) else "gate"
    ordered = sorted(stations_acts, key=lambda a: a.span[0])
    clusters = []
    for a in ordered:
        if clusters and a.span[0] <= max(b.span[1] for b in clusters[-1]) + 1.5 * D:
            clusters[-1].append(a)
        else:
            clusters.append([a])
    stations = []
    for cl in clusters:
        work = [a for a in cl if a.role == "work"]
        gates = sorted([a for a in cl if a.role == "gate"], key=lambda a: a.span[0])
        mid = np.mean([0.5 * (a.span[0] + a.span[1]) for a in work]) if work else None
        if mid is not None:
            stop = [g for g in gates if 0.5 * (g.span[0] + g.span[1]) > mid]
            hold = [g for g in gates if 0.5 * (g.span[0] + g.span[1]) <= mid]
        else:
            stop, hold = gates[-1:], gates[:-1]
        stop = stop[0] if stop else None
        hold = hold[-1] if hold else None
        extra = [g for g in gates if g is not stop and g is not hold]
        work += extra
        lo_s = (hold.span[1] if hold else (min(a.span[0] for a in work) - 0.5 * D if work else -1e9))
        hi_s = (stop.span[0] if stop else (max(a.span[1] for a in work) + 0.5 * D if work else 1e9))
        slots = sorted(s_of[c] for c in cars if lo_s < s_of[c] < hi_s)
        if not slots and work:
            slots = [float(np.mean([0.5 * (a.span[0] + a.span[1]) for a in work]))]
        # order of work: sideways first (clamps, pushers), then up/down, then what rides on those
        def wkey(a):
            return (a.parent is not None, abs(a.axis @ up) > 0.7 or a.kind == "R")
        work = sorted(work, key=wkey)
        caps = any(info["rider"].get(c) is not None and lo_s < s_of[c] < hi_s for c in cars) and \
            any(info["rider"].get(c) is None and s_of[c] < lo_s for c in cars)
        st = dict(stop=stop, hold=hold, work=work, slots=slots, caps=caps,
                  lo=min(a.span[0] for a in cl), hi=max(a.span[1] for a in cl))
        stations.append(st)
        log(f"  station {len(stations)} at {st['lo']:.0f}..{st['hi']:.0f} mm: {len(slots)} place(s); "
            f"stop {stop.name[:20] if stop else '-'}, hold {hold.name[:20] if hold else '-'}, work "
            + ", ".join(a.name[:20] for a in work))
        if stop is None:
            issues.append(dict(kind="no_stop", station=len(stations) - 1,
                               text=f"工位 {len(stations)} 沒有擋瓶氣缸：瓶子停不下來，改以 CAD 瓶位當停點"))
    # the capping station: from there on the bottles carry their cap
    first_caps = next((k for k, st in enumerate(stations) if st["caps"]), None)
    # say which cylinder: its place in the line and what it does there
    where = {}
    for n, st in enumerate(stations):
        for role, xs in (("擋瓶", [st["stop"]]), ("前段擋瓶", [st["hold"]]), ("作業", st["work"])):
            for x in xs:
                if x is not None:
                    where[x.k] = f"工位 {n + 1} {role}氣缸"
    for i in issues:
        if i["kind"] == "blocks":
            a = next(x for x in acts if x.k == i["act"])
            sp = getattr(a, "span", None)
            i["s"] = float(np.mean(sp)) if sp else None
            st_ = f"（{a.stroke:g} mm 行程）" if a.stroke else ""
            i["text"] = (f"{where.get(a.k, '氣缸')} {a.name[:24]}" + (f"（{i['s']:.0f} mm 處）" if sp else "")
                         + f"：收回到底{st_}仍伸進瓶子通道 {i['depth']:.1f} mm，瓶子過不去")
    return dict(R=R, info=info, D=D, prof0=prof0, prof1=prof1, tmpl=tmpl, cap_t=cap_t,
                rider_t=info["rider"].get(cap_t) if cap_t is not None else None,
                acts=acts, scene=scene, stations=stations, obstacles=obstacles, issues=issues, cap_station=first_caps)


def _pair_hits(L, scene, a, b, vals, wp):
    """do the moving parts of actuators a and b intersect at these positions?"""
    from mechanism import collide_grid, subdivide
    from simulate import penetrating
    P = scene.poses(vals)

    def tris(act):
        out = []
        for g in act.moving:
            xs = [x for x in act.groups.get(g, []) if not wp.search(L.names[x])]
            if not xs:
                continue
            Rm, t = P.get(g, (np.eye(3), np.zeros(3)))
            out.append(np.concatenate([L.world_tris(x) for x in xs]) @ Rm.T + t)
        return np.concatenate(out) if out else np.zeros((0, 3, 3))
    TA, TB = tris(a), tris(b)
    if not len(TA) or not len(TB):
        return False
    if np.any(TA.min((0, 1)) > TB.max((0, 1)) + 1) or np.any(TB.min((0, 1)) > TA.max((0, 1)) + 1):
        return False
    TA, TB = subdivide(TA)[0], subdivide(TB)[0]
    ia, ib = collide_grid(TA, TB, first=False)
    if not len(ia):
        return False
    return bool(penetrating(TA[ia], TB[ib]).any())


def simulate(L, F, wp, log=print):
    R, D, acts, scene, stations = F["R"], F["D"], F["acts"], F["scene"], F["stations"]
    prof0, prof1 = F["prof0"], F["prof1"]
    cars = F["info"]["carriers"]
    s_of = F["info"]["s"]
    sp = sorted(s_of[c] for c in cars)
    gaps = np.diff(sp)
    pitch = float(np.clip(np.median(gaps[gaps < 3 * D]) if (gaps < 3 * D).any() else 1.2 * D, D + 2, 3 * D))
    vals = {a.k: a.rest for a in acts}
    for st in stations:
        if st["stop"] is not None:
            vals[st["stop"].k] = st["stop"].engaged
    bottles = []                       # dict(id, s, cap, target, slot, station)
    nid = [0]
    events, frames = [], []
    seen = set()
    out_count = [0]
    # initial collisions between actuators (drawn touching): not counted later
    pair_ok = {}
    for st in stations:
        group = [x for x in ([st["stop"], st["hold"]] + st["work"]) if x is not None]
        for i in range(len(group)):
            for j in range(i + 1, len(group)):
                a, b = group[i], group[j]
                if set(a.moving) & set(b.moving):
                    continue
                pair_ok[(a.k, b.k)] = _pair_hits(L, scene, a, b, {x.k: x.rest for x in acts}, wp)

    def ev(kind, text, t, key=None, **kw):
        k = key or (kind, text)
        if k in seen:
            return
        seen.add(k)
        events.append(dict(kind=kind, text=text, t=round(t, 2), **kw))
        log(f"  t={t:6.1f}s {text}")

    # a cylinder that never leaves the bottles' way (already reported): the bottles are let through it, so
    # what comes after it can still be checked
    ghost = {i["act"] for i in F["issues"] if i["kind"] == "blocks"}

    def depth_bottle(s_b, cap, P):
        prof = prof1 if cap else prof0
        best, who = -np.inf, None
        for g, sdh in P.items():
            if scene.owner[g].k in ghost:
                continue
            d = depth_at(sdh, s_b, prof)
            if d > best:
                best, who = d, scene.owner[g]
        return best, who

    # per station controller
    for k, st in enumerate(stations):
        st.update(state="fill", queue=[], batch=[], step=0, t_state=0.0, idx=k, moves=[])
        st["entry"] = (st["hold"].span[0] - 0.5 * D) if st["hold"] else (st["slots"][0] - 1.5 * D if st["slots"] else 0)
    moving = {}                         # act.k -> (from, to, t0, dur)

    def start(a, to, t, dur=None):
        if abs(vals[a.k] - to) < 1e-6:
            return
        dur = dur or (T_TURN if a.kind == "R" else T_STROKE)
        moving[a.k] = (vals[a.k], to, t, dur)

    def hold_clear(st, bs):
        """the hold gate can close behind these workpieces without touching them"""
        h = st["hold"]
        v = dict(vals)
        v[h.k] = h.engaged
        P = scene.projected(v)
        Ph = [x for g, x in P.items() if g in h.moving]
        bad = [round(b["s"]) for b in bs
               if max((depth_at(x, b["s"], prof1 if b["cap"] else prof0) for x in Ph), default=-np.inf) > TOL_ACT]
        if bad and os.environ.get("KINESIM_FLOW_DEBUG") and abs(t / 5 - round(t / 5)) < DT / 10:
            log(f"   hold of station {st['idx'] + 1} waits for {bad}")
        return not bad

    t = 0.0
    last_feed = -1e9
    next_frame = 0.0
    while t < T_MAX and out_count[0] < N_OUT:
        # actuators
        for kk, (v0, v1, t0, dur) in list(moving.items()):
            u = min(1.0, (t - t0) / dur)
            vals[kk] = v0 + (v1 - v0) * u
            if u >= 1.0:
                del moving[kk]
        P = scene.projected(vals)
        # a moving actuator closing on a bottle
        if moving:
            for b in bottles:
                d, who = depth_bottle(b["s"], b["cap"], {g: x for g, x in P.items() if scene.owner[g].k in moving
                                                          or (scene.owner[g].parent is not None and scene.owner[g].parent.k in moving)})
                if d > TOL_ACT and who is not None:
                    ev("act_hits_bottle", f"{who.name[:30]} 動作時壓進瓶子 {d:.1f} mm（瓶子在 {b['s']:.0f} mm）", t,
                       key=("ahb", who.k, round(b["s"] / D)), act=who.k, s=b["s"], depth=d)
            for st in stations:
                group = [x for x in ([st["stop"], st["hold"]] + st["work"]) if x is not None]
                if not any(x.k in moving for x in group):
                    continue
                for i in range(len(group)):
                    for j in range(i + 1, len(group)):
                        a, b = group[i], group[j]
                        if (a.k, b.k) not in pair_ok or pair_ok[(a.k, b.k)] or not (a.k in moving or b.k in moving):
                            continue
                        if int(t / DT) % 4:
                            continue
                        if _pair_hits(L, scene, a, b, vals, wp):
                            ev("act_hits_act", f"{a.name[:24]} 與 {b.name[:24]} 互相干涉（工位 {st['idx'] + 1}）", t,
                               key=("aha", a.k, b.k), acts=[a.k, b.k])
        # feed
        if (not bottles or min(b["s"] for b in bottles) >= pitch) and t - last_feed > 0.2:
            bottles.append(dict(id=nid[0], s=0.0, cap=False, target=None, station=None, blocked=0.0))
            nid[0] += 1
            last_feed = t
        # station logic
        for st in stations:
            el = t - st["t_state"]
            busy = any(x is not None and x.k in moving for x in [st["stop"], st["hold"]] + st["work"])
            if st["state"] == "fill":
                free = [s for s in st["slots"] if not any(b.get("slot") == s and b["station"] is st for b in bottles)]
                for b in sorted(bottles, key=lambda b: -b["s"]):
                    if not free:
                        break
                    if b["station"] is None and b["target"] is None and st["entry"] - 2 * D < b["s"] <= st["entry"] + 0.5 * D \
                            and not any(st2 is not st and st2["lo"] <= b["s"] <= st2["hi"] for st2 in stations):
                        b["station"], b["slot"] = st, free.pop()   # the furthest downstream place first
                        b["target"] = b["slot"]
                        st["batch"].append(b)
                full = len(st["batch"]) == len(st["slots"]) and st["slots"]
                if full and st["hold"] is not None and vals[st["hold"].k] == st["hold"].rest and not busy \
                        and all(b["s"] > st["hold"].span[0] for b in st["batch"]) and hold_clear(st, bottles):
                    start(st["hold"], st["hold"].engaged, t)
                arrived = full and all(abs(b["s"] - b["slot"]) < 0.3 or (b["blocked"] > 0.3 and b.get("by") == "act" and abs(b["s"] - b["slot"]) < 0.5 * D)
                                       for b in st["batch"])
                if arrived and not busy and (st["hold"] is None or vals[st["hold"].k] == st["hold"].engaged):
                    for b in st["batch"]:
                        if abs(b["s"] - b["slot"]) >= 0.3:
                            ev("offset", f"工位 {st['idx'] + 1} 瓶子停在 {b['s']:.0f} mm，與圖面瓶位差 {b['s'] - b['slot']:+.1f} mm", t,
                               key=("off", st["idx"], round(b["slot"])), s=b["s"], dev=b["s"] - b["slot"])
                    st["state"], st["t_state"], st["step"] = "work", t, 0
            elif st["state"] == "work":
                if busy:
                    continue
                if st["step"] < len(st["work"]):
                    a = st["work"][st["step"]]
                    start(a, a.engaged, t)
                    st["step"] += 1
                else:
                    st["state"], st["t_state"] = "dwell", t
            elif st["state"] == "dwell":
                if el >= T_DWELL:
                    if st is (stations[F["cap_station"]] if F["cap_station"] is not None else None):
                        for b in st["batch"]:
                            b["cap"] = True
                    st["state"], st["t_state"], st["step"] = "unwork", t, len(st["work"]) - 1
            elif st["state"] == "unwork":
                if busy:
                    continue
                if st["step"] >= 0:
                    a = st["work"][st["step"]]
                    if a.kind == "R":
                        vals[a.k] = a.rest          # a full turn ends where it began
                    else:
                        start(a, a.rest, t)
                    st["step"] -= 1
                else:
                    if st["stop"] is not None:
                        start(st["stop"], st["stop"].rest, t)
                    st["state"], st["t_state"] = "release", t
            elif st["state"] == "release":
                if busy:
                    continue
                for b in st["batch"]:
                    b["target"] = None
                    b["slot"] = None
                gone = all(b["s"] > (st["stop"].span[1] if st["stop"] else st["hi"]) + 0.5 * D or b not in bottles
                           for b in st["batch"])
                if gone:
                    for b in st["batch"]:
                        b["station"] = None
                    st["batch"] = []
                    if st["stop"] is not None:
                        start(st["stop"], st["stop"].engaged, t)
                    if st["hold"] is not None:
                        start(st["hold"], st["hold"].rest, t)
                    st["state"], st["t_state"] = "fill", t
        # gates the run treats as closed: a bottle stops one millimetre short of them (the geometry of a gate
        # that never leaves the way is not used, see ghost); a full station holds the next bottles back
        r0 = 0.5 * D
        barriers = []
        for st in stations:
            for g, who in ((st["stop"], None), (st["hold"], st)):
                if g is None:
                    continue
                closed = abs(vals[g.k] - g.engaged) < abs(vals[g.k] - g.rest)
                if g is st["hold"]:
                    closed = closed or (len(st["batch"]) == len(st["slots"]) and st["state"] == "fill")
                if closed:
                    # (position, the station whose batch may pass): the batch passes its own hold gate
                    x = g.span[0] - r0 - 1.0
                    if g is st["stop"] and st["slots"]:
                        x = max(x, max(st["slots"]))       # the drawn place against the stop
                    barriers.append((x, st if g is st["hold"] else None))
        # bottles move, front first
        bottles.sort(key=lambda b: -b["s"])
        ahead = None
        for b in bottles:
            want = b["s"] + SPEED * DT
            by = None
            if b["target"] is not None and b["target"] < want:
                want, by = b["target"], "target"
            for x in barriers:
                if b["s"] <= x[0] and want > x[0] and x[1] is not b["station"]:
                    want, by = x[0], "gate"
            if ahead is not None and ahead["s"] - D < want:
                want, by = ahead["s"] - D, "queue"
            want = max(want, b["s"])
            new = want
            if new > b["s"]:
                d, who = depth_bottle(new, b["cap"], P)
                if d > TOL_ACT:
                    lo_, hi_ = b["s"], new
                    for _ in range(12):
                        mid = 0.5 * (lo_ + hi_)
                        if depth_bottle(mid, b["cap"], P)[0] > TOL_ACT:
                            hi_ = mid
                        else:
                            lo_ = mid
                    new = lo_
                    by = "act"
                    expected = who is not None and b["station"] is not None and who is b["station"]["stop"]
                    expected = expected or (who is not None and any(st["hold"] is who for st in stations))
                    if not expected and who is not None:
                        ev("bottle_hits_act", f"瓶子在 {new:.0f} mm 撞到 {who.name[:30]}", t,
                           key=("bha", who.k, round(new / D)), act=who.k, s=new)
            b["blocked"] = b["blocked"] + DT if new - b["s"] < 0.2 * SPEED * DT else 0.0
            b["by"] = by
            b["s"] = new
            ahead = b
        for b in [b for b in bottles if b["s"] >= R.total - 0.5]:
            bottles.remove(b)
            out_count[0] += 1
        if os.environ.get("KINESIM_FLOW_DEBUG") and abs(t / 5 - round(t / 5)) < DT / 10:
            log(f"   t={t:.0f} " + " | ".join(f"st{st['idx'] + 1} {st['state']} batch {[round(b['s']) for b in st['batch']]}" for st in stations)
                + f" | front {max((b['s'] for b in bottles), default=0):.0f} n={len(bottles)} out={out_count[0]}")
        if t >= next_frame:
            frames.append(dict(t=round(t, 2), b=[[b["id"], round(b["s"], 1), int(b["cap"])] for b in bottles],
                               a={a.k: round(vals[a.k], 2) for a in acts if a in sum(([s["stop"], s["hold"]] + s["work"] for s in stations), [])}))
            next_frame += FRAME_DT
        t += DT
    cyc = None
    if out_count[0] >= 2:
        cyc = round(t / out_count[0], 1)
    return dict(frames=frames, events=events, pitch=pitch, t_end=round(t, 1), out=out_count[0], cycle_s=cyc)


FORCE_REVERSE = None


def build(wd, log=print):
    """the line run of a finished analysis -> lineflow.pkl (None when there is no workpiece route)"""
    import analyze_layout as al
    import workpiece
    import json
    global FORCE_REVERSE
    try:      # the end the workpieces come in from, as the user chose it: reversed against the automatic choice
        FORCE_REVERSE = bool(json.load(open(os.path.join(wd, "flow_dir.json"), encoding="utf-8")).get("reverse"))
    except Exception:
        FORCE_REVERSE = None
    L, res = al.load(wd)
    wp = workpiece.install(wd, L, res)
    recs = pickle.load(open(os.path.join(wd, "assessment.pkl"), "rb"))
    F = analyse(L, None, res, recs, wp, log)
    out = None
    if F is not None and F["stations"]:
        S = simulate(L, F, wp, log)
        R = F["R"]
        st_out = []
        for st in F["stations"]:
            st_out.append(dict(lo=st["lo"], hi=st["hi"], slots=st["slots"],
                               stop=st["stop"].k if st["stop"] else None, hold=st["hold"].k if st["hold"] else None,
                               work=[a.k for a in st["work"]], caps=st["caps"]))
        acts = {}
        for a in F["acts"]:
            acts[a.k] = dict(kind=a.kind, axis=a.axis.tolist(), pivot=a.pivot.tolist(), rest=a.rest,
                             engaged=getattr(a, "engaged", None), parent=a.parent.k if a.parent else None,
                             unit={int(g): (u.tolist() if isinstance(u, np.ndarray) else float(u)) for g, u in a.unit.items()},
                             moving=a.moving, groups={int(g): v for g, v in a.groups.items() if g in a.moving},
                             name=a.name, estimated_clear=bool(getattr(a, "estimated_clear", False)))
        out = dict(route=R.world(), up=R.up.tolist(), total=R.total, D=F["D"], tmpl=F["tmpl"], cap_tmpl=F["rider_t"],
                   cap_t=F["cap_t"], carriers=F["info"]["carriers"], riders=F["info"]["rider"],
                   s=F["info"]["s"], direction_known=F["info"]["direction_known"],
                   stations=st_out, acts=acts, obstacles=F["obstacles"], issues=F["issues"] + S["events"],
                   frames=S["frames"], pitch=S["pitch"], cycle_s=S["cycle_s"], t_end=S["t_end"],
                   assumptions=dict(speed=SPEED, stroke_s=T_STROKE, turn_s=T_TURN, dwell_s=T_DWELL))
    pickle.dump(out, open(os.path.join(wd, "lineflow.pkl"), "wb"))
    return out


def group_poses(acts, vals):
    """{group: (R, t)} of every actuator's moving groups at these positions (parents first), from build()'s acts"""
    out = {}
    order = sorted(acts, key=lambda k: acts[k]["parent"] is not None)
    for k in order:
        a = acts[k]
        v = vals.get(k, a["rest"])
        for g in a["moving"]:
            u = a["unit"][g]
            if a["kind"] == "P":
                T = (np.eye(3), np.asarray(u, float) * v)
            else:
                Rm = _rod(a["axis"], np.radians(v) * u)
                T = (Rm, np.asarray(a["pivot"]) - Rm @ np.asarray(a["pivot"]))
            out[g] = _compose(out[g], T) if g in out else T
    return out


def view_data(wd, L):
    """the line run for the 3D view (scene.json "flow"), None without one"""
    p = os.path.join(wd, "lineflow.pkl")
    if not os.path.exists(p):
        return None
    F = pickle.load(open(p, "rb"))
    if not F:
        return None
    acts = F["acts"]
    hide = set(F["carriers"]) | set(F["riders"].values())
    # caps drawn at the height of the caps on the bottles but not over one (left-over copies): they would hang in
    # the air once the bottles move; caps waiting in a feeder are at another height and stay
    rid = list(set(F["riders"].values()))
    if rid:
        upv = np.asarray(F["up"], float)
        hgt = lambda i: float((L.lo[i] + L.hi[i]) @ upv / 2)
        h0, shapes = np.median([hgt(i) for i in rid]), {(L.inst[i][2], L.names[i]) for i in rid}
        hide |= {i for i in range(len(L.inst)) if (L.inst[i][2], L.names[i]) in shapes and abs(hgt(i) - h0) < 2.0}
    gids = {}
    for k, a in acts.items():
        for g in a["moving"]:
            ids = [int(x) for x in a["groups"].get(g, []) if x not in hide]
            if ids:
                gids[g] = ids
    gs = sorted(gids)
    rest = {k: a["rest"] for k, a in acts.items()}
    frames = []
    last = None
    for fr in F["frames"]:
        vals = dict(rest)
        vals.update({int(k): v for k, v in fr["a"].items()})
        P = group_poses(acts, vals)
        row = [np.round(np.r_[P[g][0].ravel(), P[g][1]], 4).tolist() if g in P else None for g in gs]
        frames.append({"t": fr["t"], "b": fr["b"], "p": row if row != last else 0})
        last = row
    names = {k: a["name"] for k, a in acts.items()}
    st = []
    first_cap = next((n for n, s in enumerate(F["stations"]) if s["caps"]), None)
    for n, s in enumerate(F["stations"]):
        st.append({"lo": round(s["lo"], 1), "hi": round(s["hi"], 1), "slots": [round(x, 1) for x in s["slots"]],
                   "stop": names.get(s["stop"]), "hold": names.get(s["hold"]), "work": [names[k] for k in s["work"]],
                   "caps": n == first_cap})
    issues = [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in i.items() if k in ("kind", "text", "t", "s", "depth")}
              for i in F["issues"]]
    obst = [{"name": o["name"], "s0": round(o["s0"], 1), "s1": round(o["s1"], 1), "depth": round(o["depth"], 1),
             "cap_only": o["cap_only"]} for o in F["obstacles"]]
    return {"route": [[round(x, 2) for x in q] for q in F["route"]], "up": [round(float(x), 5) for x in F["up"]], "D": round(F["D"], 1), "tmpl": int(F["tmpl"]),
            "tmpl_s": round(F["s"][F["tmpl"]], 2),
            "cap": int(F["cap_tmpl"]) if F.get("cap_tmpl") is not None else None,
            "cap_s": round(F["s"][F["cap_t"]], 2) if F.get("cap_t") is not None else None,
            "hide": sorted(int(x) for x in hide), "groups": [gids[g] for g in gs], "frames": frames,
            "stations": st, "issues": issues, "obstacles": obst, "cycle_s": F["cycle_s"], "t_end": F["t_end"],
            "direction_known": F["direction_known"], "assumptions": F["assumptions"]}

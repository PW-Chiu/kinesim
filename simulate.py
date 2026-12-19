"""Kinematic sweep of one joint inside a mechanism (loops allowed) + interference check."""
import os
import time
import re
import numpy as np
from mechanism import StaticSet, joint_rows, joint_residual, mobility, apply_twist, collide_grid, subdivide, block_lstsq, \
    tri_bounds, xform, _native


def _f64(*xs):
    return all(isinstance(x, np.ndarray) and x.dtype == np.float64 and x.ndim == 3 for x in xs)


def crossing_depth(TA, TB):
    """how far intersecting triangles poke through each other's plane (smaller side), per pair"""
    nat = _native()
    if nat is not None and _f64(TA, TB):
        return nat.crossing_depth(np.ascontiguousarray(TA), np.ascontiguousarray(TB))
    def ext(T, U):
        n = np.cross(U[:, 1] - U[:, 0], U[:, 2] - U[:, 0])
        n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
        s = np.einsum("ijk,ik->ij", T - U[:, :1], n)
        return np.minimum(s.max(1), -s.min(1))
    return np.minimum(ext(TA, TB), ext(TB, TA))


def penetrating(TA, TB, tol=0.05):
    """True for intersecting triangle pairs where an edge pierces the *interior* of the other triangle
    (edge-on-edge touching is not interference)."""
    nat = _native()
    if nat is not None and _f64(TA, TB):
        return nat.penetrating(np.ascontiguousarray(TA), np.ascontiguousarray(TB), float(tol))
    out = np.zeros(len(TA), bool)
    for X, Y in ((TA, TB), (TB, TA)):
        e1, e2 = Y[:, 1] - Y[:, 0], Y[:, 2] - Y[:, 0]
        n = np.cross(e1, e2)
        area2 = np.linalg.norm(n, axis=1)
        for a, b in ((0, 1), (1, 2), (2, 0)):
            P0, d = X[:, a], X[:, b] - X[:, a]
            p = np.cross(d, e2)
            det = np.einsum("ij,ij->i", e1, p)
            ok = np.abs(det) > 1e-14
            inv = np.where(ok, 1.0 / np.where(ok, det, 1), 0)
            s = P0 - Y[:, 0]
            u = np.einsum("ij,ij->i", s, p) * inv
            q = np.cross(s, e1)
            v = np.einsum("ij,ij->i", d, q) * inv
            tt = np.einsum("ij,ij->i", e2, q) * inv
            w = 1 - u - v
            hit = ok & (u >= 0) & (v >= 0) & (w >= 0) & (tt >= 0) & (tt <= 1)
            # distance of the piercing point to the triangle boundary ~ min barycentric * height
            edge_len = np.maximum.reduce([np.linalg.norm(Y[:, 1] - Y[:, 0], axis=1), np.linalg.norm(Y[:, 2] - Y[:, 1], axis=1),
                                          np.linalg.norm(Y[:, 0] - Y[:, 2], axis=1)])
            height = area2 / np.maximum(edge_len, 1e-12)
            inner = np.minimum(np.minimum(u, v), w) * height > tol
            # and the piercing point must not sit at the end of the piercing edge either
            seg = np.linalg.norm(d, axis=1)
            mid = np.minimum(tt, 1 - tt) * seg > tol
            # the edge must cross the plane, not lie in it (coplanar sliding faces are contact, not interference)
            transversal = np.abs(np.einsum("ij,ij->i", d, n)) > 0.02 * seg * area2
            out |= hit & inner & mid & transversal
    return out


def joint_rate(j, x, idx, poses):
    """Relative rate of joint j for global twist vector x (6 per group: w, v at origin)."""
    a, b = idx[j["g1"]], idx[j["g2"]]
    w1, v1 = x[6 * a:6 * a + 3], x[6 * a + 3:6 * a + 6]
    w2, v2 = x[6 * b:6 * b + 3], x[6 * b + 3:6 * b + 6]
    R1, t1 = poses[j["g1"]]
    d = R1 @ j["d"]
    p = R1 @ j["p"] + t1
    if j["kind"] == "R":
        return (w2 - w1) @ d
    return ((v2 + np.cross(w2, p)) - (v1 + np.cross(w1, p))) @ d


def rate_row(j, idx, poses, n):
    """joint_rate is linear in the twist vector: rate = row @ x.  One row per joint, then the rates of all
    null-space vectors are one matrix product (it was one Python call per joint per vector, 7 million
    calls on a printer's Z sweep)."""
    a, b = idx[j["g1"]], idx[j["g2"]]
    R1, t1 = poses[j["g1"]]
    d = R1 @ j["d"]
    row = np.zeros(6 * n)
    if j["kind"] == "R":
        row[6 * b:6 * b + 3] += d
        row[6 * a:6 * a + 3] -= d
        return row
    p = R1 @ j["p"] + t1
    pd = np.cross(p, d)
    row[6 * b:6 * b + 3] += pd
    row[6 * b + 3:6 * b + 6] += d
    row[6 * a:6 * a + 3] -= pd
    row[6 * a + 3:6 * a + 6] -= d
    return row


def constraint_matrix(js, groups, ground, poses, belts=None):
    idx = {g: k for k, g in enumerate(groups)}
    n = len(groups)
    rows, res = [], []
    for j in js:
        r = joint_rows(j, poses)
        full = np.zeros((len(r), 6 * n))
        a, b = idx[j["g1"]], idx[j["g2"]]
        full[:, 6 * a:6 * a + 6] += r[:, :6]
        full[:, 6 * b:6 * b + 6] += r[:, 6:]
        rows.append(full)
        res.append(joint_residual(j, poses))
    if belts:
        from belts import rows as belt_rows
        br = belt_rows(belts, idx, poses)
        if br:
            rows.append(np.array(br))
            res.append(np.zeros(len(br)))     # velocity-level only, like a screw's lead
    gi = idx[ground]
    G = np.zeros((6, 6 * n))
    G[:, 6 * gi:6 * gi + 6] = np.eye(6)
    return np.vstack(rows + [G]), np.concatenate(res + [np.zeros(6)])


class _InWorld:
    """triangles kept in a body's frame, handed out in world coordinates (only the ones asked for)"""
    def __init__(self, T, R, t):
        self.T, self.R, self.t = T, R, t

    def __getitem__(self, k):
        return self.T[k] @ self.R.T + self.t

    def __len__(self):
        return len(self.T)


def _member(x, sorted_unique):
    """np.isin for a pre-sorted unique array (binary search, no re-sorting)"""
    if len(sorted_unique) == 0:
        return np.zeros(len(x), bool)
    k = np.searchsorted(sorted_unique, x)
    k[k >= len(sorted_unique)] = len(sorted_unique) - 1
    return sorted_unique[k] == x


NEAR_MIN = 10**12        # _near_static is off: on a production-line test model it made some sweeps much slower
RAIL = re.compile(r"MGN\d|HGR|HGH|HGW|MGW|linear\s*(rail|guide)|導軌|导轨|直線滑軌|直线滑轨|線軌|线轨", re.I)


class Sweeper:
    def __init__(self, L, A, res, mech, driver, lock_others=True):
        self.L, self.A, self.res, self.m = L, A, res, mech
        self.j = driver
        self.groups, self.ground = mech["groups"], mech["ground"]
        self.idx = {g: k for k, g in enumerate(self.groups)}
        self.js = mech["joints"]
        self.Lsc = mech["Lsc"]
        self.N = A["N"]
        # exclusion keys for faces in contact at the start
        keys = []
        for (i, k), c in res.items():
            for fa in c["faces_i"]:
                for fb in c["faces_j"]:
                    keys.append((((i * 4096 + fa) * 4096 + k) * 4096 + fb))
                    keys.append((((k * 4096 + fb) * 4096 + i) * 4096 + fa))
        self.excl_keys = np.unique(np.array(keys, dtype=np.int64))

    def rest_null(self, poses):
        """the mechanism's motions at the CAD pose, computed once per mechanism (not once per driver: one
        SVD of a 900-body printer frame took 43 s, and each of its 384 sweeps began with it)"""
        n0 = self.m.get("_null0")
        if n0 is None:
            return None
        for g in self.groups:
            R, t = poses[g]
            if t.any() or not (R[0, 0] == 1.0 and R[1, 1] == 1.0 and R[2, 2] == 1.0 and
                               not (R - np.diag(np.diag(R))).any()):
                return None
        return n0

    def solve_twist(self, poses):
        null = self.rest_null(poses)
        if null is None:
            null = mobility(self.js, self.groups, self.ground, poses, self.Lsc, self.m.get("belts"))
        if len(null) == 0:
            return None
        g = np.asarray(null) @ rate_row(self.j, self.idx, poses, len(self.groups))
        if np.abs(g).max() < 1e-12:
            return None
        c = g / (g @ g)                      # minimum-norm combination with driver rate = 1
        return c @ null

    def _centres(self):
        if getattr(self, "_cx", None) is None:
            cs = []
            for g in self.groups:
                xs = [x for x in self.A["groups"][g] if x < self.N and self.L.lo[x][0] < 1e8]
                c = (self.L.lo[xs].min(0) + self.L.hi[xs].max(0)) / 2 if xs else np.zeros(3)
                cs.append(np.array([[0, -c[2], c[1]], [c[2], 0, -c[0]], [-c[1], c[0], 0]]))
            self._cx = cs
        return self._cx

    def correct(self, poses, iters=3, along=None):
        if getattr(self, "_const", None) is not None:
            return poses         # one body, constant twist, exact integration: nothing drifts
        for _ in range(iters):
            Am, r = constraint_matrix(self.js, self.groups, self.ground, poses)
            if np.abs(r).max() < 1e-7:
                break
            gk = 6 * self.idx[self.ground]                  # the ground stays put; chains solved apart
            dx = -block_lstsq(Am, r, range(gk, gk + 6))
            # a correction moves things about as far as they are off; much more means it went along a
            # direction the joints hardly fix (bed + three screws): cap it
            d6 = dx.reshape(-1, 6)
            mag = float((np.linalg.norm(d6[:, :3], axis=1) * self.Lsc + np.linalg.norm(d6[:, 3:], axis=1)).max())
            lim = 50.0 * float(np.abs(r).max()) + 0.002
            if mag > lim:
                dx *= lim / mag
            for g in self.groups:
                k = self.idx[g]
                poses[g] = apply_twist(poses[g], dx[6 * k:6 * k + 3], dx[6 * k + 3:6 * k + 6], 1.0)
        return poses

    # ---------- closed-form motion for mechanisms with fixed transmission ratios
    def try_tree(self, span, h=None, log=None):
        """Lead screws, slides, belts, pulleys, gear trains: every joint keeps the same rate ratio to the
        driver over the whole motion, so each body moves relative to the body it hangs on by one fixed screw
        motion.  Then the pose of every body at any travel s is a product of exponentials along a tree of
        joints from the ground: exact, no step-by-step solving (an SVD per step, 20 sub-steps per 5 mm of a
        lead screw), no drift.  Accepted only if it matches the step-by-step solution at several places over
        the travel (a linkage, where ratios change, fails the test and keeps the normal integration)."""
        if getattr(self, "_const", None) is not None:
            return False
        P0 = {g: (np.eye(3), np.zeros(3)) for g in self.groups}
        x0 = self.solve_twist(P0)
        if x0 is None:
            return False
        idx = self.idx
        # spanning tree from the ground over the joints
        nb = {}
        for j in self.js:
            nb.setdefault(j["g1"], []).append(j["g2"])
            nb.setdefault(j["g2"], []).append(j["g1"])
        parent, order, seen = {}, [], {self.ground}
        q = [self.ground]
        while q:
            g = q.pop(0)
            for o in nb.get(g, []):
                if o not in seen and o in idx:
                    seen.add(o)
                    parent[o] = g
                    order.append(o)
                    q.append(o)
        for g in self.groups:                       # bodies tied in only by a belt: relative to the ground
            if g not in seen and g != self.ground:
                parent[g] = self.ground
                order.append(g)
        X = x0.reshape(-1, 6)
        xi = {g: X[idx[g]] - X[idx[parent[g]]] for g in order}
        self._tree = (order, parent, xi)
        why = ""
        try:
            ok = True
            kin_h = h if h is not None else (np.radians(1.0) if self.j["kind"] == "R" else 0.5)
            lin = self.j["kind"] != "R"
            for s in (0.5 * span, -0.5 * span, span, -span):
                # raw closed form, no correction: a loop of joints (slide + pivot) closes up to the round-off
                # of the start twist (0.006 mm after 150 mm on a printer bed); a linkage whose ratios change
                # misses by far more
                Pt = self._tree_step(P0, s, fix=False)[0]
                res = max((float(np.abs(joint_residual(j, Pt)).max()) for j in self.js), default=0.0)
                if res > 0.01 + 1e-4 * abs(s) * (1.0 if lin else self.Lsc):
                    why = f"loop residual {res:.3g} at {s:g}"
                    ok = False
                    break
                Pt = self.step(P0, s)
                if Pt is None:
                    ok = False
                    break
                Pt = Pt[0]
                # there, the velocities the joints allow (solved afresh) must still be the tree's fixed ratios:
                # every body's twist, compared at the body's own centre and size
                xn = self.solve_twist(Pt)
                if xn is None:
                    why = f"no motion at {s:g}"
                    ok = False
                    break
                xt = self._tree_twist(Pt)
                errs, scs = [], []
                for g in self.groups:
                    if g == self.ground:
                        continue
                    c, ext = self._centre_ext(g, Pt)
                    k = idx[g]
                    wn, vn = xn[6 * k:6 * k + 3], xn[6 * k + 3:6 * k + 6]
                    wt, vt = xt[g]
                    errs.append(np.linalg.norm(wn - wt) * ext + np.linalg.norm((vn + np.cross(wn, c)) - (vt + np.cross(wt, c))))
                    scs.append(np.linalg.norm(wt) * ext + np.linalg.norm(vt + np.cross(wt, c)))
                sc = max(scs, default=0.0)
                err = max(errs, default=0.0) / max(sc, 1e-12)
                if err > 2e-3:
                    why = f"transmission ratio changes by {err:.3g} at {s:g}"
                    ok = False
                    break
        except Exception as e:
            why = repr(e)[:80]
            ok = False
        if not ok:
            self._tree = None
        if log:
            log(f"closed-form motion: {'yes' if ok else 'no (' + why + ')'}")
        return ok

    def _tree_twist(self, poses):
        """world twist (w, v at the origin) of every body for driver rate 1, from the tree's fixed relative
        twists: each one carried into the world by the pose of the body it hangs on, plus that body's twist"""
        order, parent, xi = self._tree
        out = {self.ground: (np.zeros(3), np.zeros(3))}
        for g in order:
            p = parent[g]
            Rp, tp = poses[p]
            w_, v_ = Rp @ xi[g][:3], Rp @ xi[g][3:]
            v_ = v_ + np.cross(tp, w_)
            wp, vp = out[p]
            out[g] = (wp + w_, vp + v_)
        for g in self.groups:
            out.setdefault(g, (np.zeros(3), np.zeros(3)))
        return out

    def _centre_ext(self, g, poses):
        """world centre and half size of a body's parts at this pose"""
        cc = self.__dict__.setdefault("_cext", {})
        if g not in cc:
            xs = [x for x in self.A["groups"][g] if x < self.N and self.L.lo[x][0] < 1e8]
            if xs:
                lo, hi = self.L.lo[xs].min(0), self.L.hi[xs].max(0)
                cc[g] = ((lo + hi) / 2, max(float(np.linalg.norm(hi - lo)) / 2, 1.0))
            else:
                cc[g] = (np.zeros(3), 1.0)
        c0, ext = cc[g]
        R, t = poses[g]
        return R @ c0 + t, ext

    def _tree_step(self, poses, ds, fix=True):
        order, parent, xi = self._tree
        new = {self.ground: poses[self.ground]}
        for g in order:
            p = parent[g]
            Rp, tp = poses[p]
            Rc, tc = poses[g]
            Q = (Rp.T @ Rc, Rp.T @ (tc - tp))             # child seen from its parent
            w, v = xi[g][:3], xi[g][3:]
            Q = apply_twist(Q, w, v, ds)
            Rn, tn = new[p]
            new[g] = (Rn @ Q[0], Rn @ Q[1] + tn)
        for g in self.groups:
            new.setdefault(g, poses[g])
        if fix:
            new = self.correct(new, iters=2)               # one Newton pass closes the loops exactly again
        x = np.zeros(6 * len(self.groups))                 # (callers of step() do not use the twist)
        return new, x

    def _wmax(self, x):
        """fastest turning rate that integration has to follow in small pieces.  A body that only spins on an
        axis line fixed in the machine (a lead screw in its bearings, a pulley, a motor shaft, and whatever
        turns on the same line as one of those) moves exactly with its constant twist however far it turns:
        it does not count.  Neither does a body tied in by belt alone (no joint to keep on a guide).  A belt
        drawn over a wrong radius can make a small pulley turn 36 rad per mm of bed travel; counting it split
        each 2 mm step into 400 pieces (a 30 min sweep)."""
        X = x.reshape(-1, 6)
        jn = self.__dict__.get("_jn")
        if jn is None or self.__dict__.get("_jn_key") is not self.js:
            jn = {}
            for j in self.js:
                if j["kind"] in ("R", "C", "H"):
                    jn.setdefault(j["g1"], []).append(j)
                    jn.setdefault(j["g2"], []).append(j)
            self._jn, self._jn_key = jn, self.js
        tied = {g for j in self.js for g in (j["g1"], j["g2"])}
        sc = max(1.0, float(np.abs(X).max()))
        still = lambda g: g == self.ground or g not in self.idx or np.abs(X[self.idx[g]]).max() <= 1e-9 * sc

        def line(g):                                   # axis line of a zero-pitch rotation, else None
            w, v = X[self.idx[g], :3], X[self.idx[g], 3:]
            wn = float(np.linalg.norm(w))
            if wn < 1e-12 or abs(w @ v) > 1e-6 * wn * max(1.0, float(np.linalg.norm(v))):
                return None
            return w / wn, np.cross(w, v) / wn ** 2

        def on_line(L_, j):                            # the joint's axis is that line
            d = np.asarray(j["d"], float)
            d = d / (np.linalg.norm(d) or 1.0)
            if np.linalg.norm(np.cross(L_[0], d)) > 1e-3:
                return False
            q = np.asarray(j["p"], float) - L_[1]
            return float(np.linalg.norm(q - (q @ L_[0]) * L_[0])) < 1.0

        lines = {g: line(g) for g in self.idx if not still(g)}
        fixed = set()
        grow = True
        while grow:                                    # spread from bodies turning on a still body
            grow = False
            for g, L_ in lines.items():
                if g in fixed or L_ is None:
                    continue
                for j in jn.get(g, ()):
                    o = j["g2"] if j["g1"] == g else j["g1"]
                    if (still(o) or (o in fixed and on_line(lines[o], j))) and on_line(L_, j):
                        fixed.add(g)
                        grow = True
                        break
        best = 0.0
        for g in lines:
            if g in fixed or g not in tied:
                continue
            best = max(best, float(np.linalg.norm(X[self.idx[g], :3])))
        return best

    def step(self, poses, ds):
        if getattr(self, "_tree", None) is not None:
            return self._tree_step(poses, ds)
        x = self.solve_twist(poses)
        if x is None:
            return None
        # a lead screw turns a lot per mm of travel (8 mm lead: 5 mm is 225 deg): integrate in pieces of
        # at most ~10 deg of the fastest turning body so the bodies stay on their guides
        wmax = self._wmax(x) * abs(ds)
        if wmax > 0.18 and not getattr(self, "_substep", False):
            n_ = int(np.ceil(wmax / 0.18))
            self._substep = True
            try:
                cur, xl = poses, None
                for _ in range(n_):
                    r_ = self.step(cur, ds / n_)
                    if r_ is None:
                        return None
                    cur, xl = r_
                return cur, xl
            finally:
                self._substep = False
        # midpoint integration
        mid = {g: apply_twist(poses[g], x[6 * self.idx[g]:6 * self.idx[g] + 3],
                              x[6 * self.idx[g] + 3:6 * self.idx[g] + 6], ds / 2) for g in self.groups}
        x2 = self.solve_twist(mid)
        if x2 is None:
            return None
        if x2 @ x < 0:
            x2 = -x2
        new = {g: apply_twist(poses[g], x2[6 * self.idx[g]:6 * self.idx[g] + 3],
                              x2[6 * self.idx[g] + 3:6 * self.idx[g] + 6], ds) for g in self.groups}
        return self.correct(new, along=x2), x2

    # ---------- geometry
    def setup_geometry(self, moving_groups, margin=60.0):
        L, A = self.L, self.A
        # the same set-up again (sweep_driver prepares it, sweep() asks once more): keep what is there,
        # including whatever post_setup trimmed
        key = (tuple(sorted(int(g) for g in moving_groups)), float(getattr(self, "reach", 300.0)), float(margin),
               tuple(sorted((int(g), tuple(xs)) for g, xs in getattr(self, "riders", {}).items())))
        self._setup_fresh = getattr(self, "_setup_key", None) != key or not hasattr(self, "geo")
        if not self._setup_fresh:
            return
        self._setup_key = key
        self.mov_inst = {g: [x for x in A["groups"][g] if x < self.N and L.lo[x][0] < 1e8] for g in moving_groups}
        # other mechanisms mounted on a moving body ride along (rollers on a flipping fork)
        for g, xs in getattr(self, "riders", {}).items():
            if g in self.mov_inst:
                self.mov_inst[g] = self.mov_inst[g] + [x for x in xs if x not in self.mov_inst[g]]
        allm = [x for v in self.mov_inst.values() for x in v]
        lo = L.lo[allm].min(0)
        hi = L.hi[allm].max(0)
        # rotation sweeps: grow the box by the radius about the driver axis
        if self.j["kind"] == "R":
            c = (lo + hi) / 2
            rad = np.linalg.norm(hi - lo) / 2 + np.linalg.norm(np.cross(c - self.j["p"], self.j["d"]))
            lo, hi = c - rad, c + rad
        else:                       # translation: sweep the box along the axis over the whole travel
            reach = float(getattr(self, "reach", 300.0))
            dd = np.asarray(self.j["d"], float)
            dd = dd / np.linalg.norm(dd)
            lo, hi = np.minimum(lo, np.minimum(lo + dd * reach, lo - dd * reach)), np.maximum(hi, np.maximum(hi + dd * reach, hi - dd * reach))
        lo, hi = lo - margin, hi + margin
        ms = set(allm)
        self.static_inst = [i for i in range(len(L.inst)) if i not in ms and
                            np.all(L.lo[i] <= hi) and np.all(L.hi[i] >= lo)]

        def lru(name, bound):
            """per-worker cache of instance geometry, least recently used dropped first.  It used to be
            cleared completely when full, and a conveyor line refilled it hundreds of times per run."""
            c = L.__dict__.setdefault(name, {})
            size = L.__dict__.setdefault(name + "_n", [0])

            def get(i, make):
                v = c.pop(i, None)
                if v is None:
                    v = make(i)
                    size[0] += len(v[0])
                    while c and size[0] > bound:
                        size[0] -= len(c.pop(next(iter(c)))[0])
                c[i] = v                                   # (re)inserted last = most recently used
                return v
            return get

        raw_get = lru("_world_cache", 2_000_000)

        def raw(i):
            def make(i):
                t = L.world_tris(i)
                return (t, *tri_bounds(t), L.tri_face[L.inst[i][2]])
            return raw_get(i, make)

        sub_get = lru("_sub_cache", int(os.environ.get("KINESIM_SUBCACHE", 1_200_000)))

        def whole(i):
            """instance i cut into <= 30 mm triangles, kept for the next sweep: neighbouring rollers share
            the same frame parts and each of them used to cut those up again"""
            if ntri(i) > 60_000:
                return None

            def make(i):
                t, _, _, f = raw(i)
                T_, _, F_ = subdivide(t, 30.0, np.zeros(len(t), int), f)
                return (T_, F_, *tri_bounds(T_))
            return sub_get(i, make)

        def ntri(i):                                       # triangle count without transforming the part
            return len(L.mesh[L.inst[i][2]][1])

        def pack(insts, box=None):
            T, I, F = [], [], []
            done_T, done_I, done_F = [], [], []
            for i in insts:
                w = whole(i) if ntri(i) <= 60_000 else None
                if w is not None:
                    t, f = w[0], w[1]
                    if box is not None:
                        k = np.all((w[2] <= box[1]) & (w[3] >= box[0]), 1)
                        t, f = t[k], f[k]
                    if len(t):
                        done_T.append(t); done_I.append(np.full(len(t), i)); done_F.append(f)
                    continue
                t, tlo, thi, f = raw(i)
                if box is not None:
                    k = np.all((tlo <= box[1]) & (thi >= box[0]), 1)
                    t, f = t[k], f[k]
                if len(t):
                    T.append(t)
                    I.append(np.full(len(t), i))
                    F.append(f)
            if T:
                T, I, F = subdivide(np.vstack(T), 30.0, np.concatenate(I), np.concatenate(F))
                if box is not None:
                    tmn_, tmx_ = tri_bounds(T)
                    k = np.all((tmn_ <= box[1]) & (tmx_ >= box[0]), 1)
                    T, I, F = T[k], I[k], F[k]
                done_T.append(T); done_I.append(I); done_F.append(F)
            if not done_T:
                return np.zeros((0, 3, 3)), np.zeros(0, int), np.zeros(0, int)
            return np.vstack(done_T), np.concatenate(done_I), np.concatenate(done_F)
        self._box = (lo, hi)
        self._pack_static = lambda insts: pack(insts, (lo, hi))
        self._pack = pack
        # mating cylinder faces (coaxial, same radius) between nearby parts are joints by design, never interference
        extra = []
        ccache = L.__dict__.setdefault("_cyl_cache", {})

        def cyls(i):
            if i not in ccache:
                p_, n_, r_, M_ = L.inst[i]
                R_, t_ = M_[:3, :3], M_[:3, 3]
                fs = [(k, f) for k, f in enumerate(L.mesh[r_][2]) if f["kind"] == "cylinder"]
                if fs:
                    ccache[i] = (np.array([k for k, _ in fs], np.int64),
                                 np.array([R_ @ f["o"] + t_ for _, f in fs]),
                                 np.array([R_ @ f["ez"] for _, f in fs]),
                                 np.array([f["r"] for _, f in fs]))
                else:
                    ccache[i] = None
            return ccache[i]
        allm = [x for v in self.mov_inst.values() for x in v]
        others = np.array(self.static_inst + allm, dtype=np.int64)
        for a in allm:
            ca = cyls(a)
            if ca is None:
                continue
            near = others[np.all(L.lo[a] <= L.hi[others] + 1, 1) & np.all(L.hi[a] >= L.lo[others] - 1, 1) & (others != a)]
            for b in near:
                cb = cyls(int(b))
                if cb is None:
                    continue
                fa, oa, da, ra = ca
                fb, ob, db, rb = cb
                par = np.abs(np.abs(da @ db.T) - 1) < 1e-4                       # (na, nb)
                off = np.linalg.norm(np.cross(ob[None] - oa[:, None], da[:, None]), axis=2) < 0.2
                rr = np.abs(ra[:, None] - rb[None]) < 0.3
                ii, kk = np.nonzero(par & off & rr)
                for x, y in zip(fa[ii], fb[kk]):
                    extra.append((((a * 4096 + int(x)) * 4096 + int(b)) * 4096 + int(y)))
                    extra.append((((int(b) * 4096 + int(y)) * 4096 + a) * 4096 + int(x)))
        if extra:
            self.excl_keys = np.unique(np.concatenate([self.excl_keys, np.array(extra, dtype=np.int64)]))
        skip = getattr(self, "inst_skip", None)       # parts whose motion changes nothing (round about the axis)
        if skip is not None:
            self.mov_inst = {g: [x for x in v if not skip(x)] for g, v in self.mov_inst.items()}
        self.geo = {g: pack(v) for g, v in self.mov_inst.items()}
        self.sgeo = self._pack_static(self.static_inst)

    def _excl_common(self, a, b, A_, IA, FA, Bt, IB, FB, poses, pins, record):
        """triangle pairs that never count: touching at rest, around a pin, skipped part pairs, faces
        sliding along a guide or turning round an axis by design"""
        key = (((IA[a].astype(np.int64) * 4096 + FA[a]) * 4096 + IB[b]) * 4096 + FB[b])
        m = _member(key, self.excl_keys)
        if pins:
            ga_ = self.inst_group[IA[a]]
            gb_ = self.inst_group[IB[b]]
            C = A_[a].mean(1)
            for g1_, g2_, pp, dd in pins:
                sel = ((ga_ == g1_) & (gb_ == g2_)) | ((ga_ == g2_) & (gb_ == g1_))
                if sel.any():
                    q = C[sel] - pp
                    dist = np.linalg.norm(q - np.outer(q @ dd, dd), axis=1)
                    mm = np.zeros(len(a), bool)
                    mm[np.nonzero(sel)[0][dist < 30.0]] = True
                    m |= mm
        if self.skip_pairs:
            pk = IA[a].astype(np.int64) * 10000 + IB[b]
            if getattr(self, "_sk_src", None) != (id(self.skip_pairs), len(self.skip_pairs)):
                self._sk = np.unique(np.array([x * 10000 + y for x, y in self.skip_pairs], dtype=np.int64))
                self._sk_src = (id(self.skip_pairs), len(self.skip_pairs))
            m |= _member(pk, self._sk)
        sk_ = getattr(self, "slide_keys", None)
        if sk_ is not None and not record and len(a):
            pk2 = IA[a].astype(np.int64) * 10000 + IB[b]
            pos = np.searchsorted(sk_, pk2)
            hit = (pos < len(sk_)) & (sk_[np.minimum(pos, len(sk_) - 1)] == pk2)
            if hit.any():
                ii = np.nonzero(hit)[0]
                Ta, Tb = A_[a[ii]], Bt[b[ii]]
                na = np.cross(Ta[:, 1] - Ta[:, 0], Ta[:, 2] - Ta[:, 0])
                nb = np.cross(Tb[:, 1] - Tb[:, 0], Tb[:, 2] - Tb[:, 0])
                na /= np.linalg.norm(na, axis=1, keepdims=True) + 1e-12
                nb /= np.linalg.norm(nb, axis=1, keepdims=True) + 1e-12
                # per slide joint, not per triangle pair (one Python step per candidate was the slow part)
                pq_ = pos[ii]
                uq, inv = np.unique(pq_, return_inverse=True)
                dw = np.array([poses[self.slide_dir[q][0]][0] @ self.slide_dir[q][1] for q in uq])[inv]
                gb_ = np.array([self.slide_dir[q][2] for q in uq], bool)[inv]
                # a face of the guide running along the slide (rail flanks, top, grooves): whatever of
                # the slider cuts it now also cut it before, a little further along.  The stop of a
                # guide faces along the motion and still counts.
                ng = np.where(gb_[:, None], nb, na)
                cand_ = np.abs((ng * dw).sum(1)) < 0.25
                gi_ = np.where(gb_, IB[b[ii]], IA[a[ii]])
                gf_ = np.where(gb_, FB[b[ii]], FA[a[ii]])
                pen0 = getattr(self, "_rest_pen", None)
                sunk = None
                if pen0 is not None and len(pen0):
                    # a part drawn sunk into a named rail at rest (the seals of a carriage wrapping the rail
                    # profile): it cuts the rail's flanks, grooves and the walls of its mounting holes all the
                    # way along by design.  For it every face of the rail is guide surface except the rail's
                    # two end faces (running off the rail still counts, as does any other part in the way).
                    oth = np.where(gb_, IA[a[ii]], IB[b[ii]]).astype(np.int64)
                    sunk = _member(gi_.astype(np.int64) * 10000 + oth, pen0)
                    if sunk.any():
                        sq = np.nonzero(sunk & ~cand_)[0]
                        if len(sq):
                            pf = np.stack([gi_[sq].astype(np.int64), gf_[sq].astype(np.int64), inv[sq].astype(np.int64)], 1)
                            up, pinv = np.unique(pf, axis=0, return_inverse=True)
                            ends = np.array([self._end_face(int(p_), int(f_), self.slide_dir[uq[k_]][1]) for p_, f_, k_ in up], bool)
                            cand_[sq[~ends[pinv.ravel()]]] = True
                # ... and only a face that runs (nearly) the whole length of the guide: the top of
                # a stop block is parallel to the slide too, but short
                if cand_.any():
                    cq = np.nonzero(cand_)[0]
                    # one answer per (part, face, slide joint)
                    trip = np.stack([gi_[cq].astype(np.int64), gf_[cq].astype(np.int64), inv[cq].astype(np.int64)], 1)
                    ut, tinv = np.unique(trip, axis=0, return_inverse=True)
                    good = np.array([self._long_face(int(p_), int(f_), self.slide_dir[uq[k_]][1]) for p_, f_, k_ in ut], bool)
                    keep_ = good[tinv.ravel()]
                    if sunk is not None:
                        keep_ = keep_ | sunk[cq]
                    cand_[cq[~keep_]] = False
                    m[ii[cand_]] = True
        rk_ = getattr(self, "spin_keys", None)
        if rk_ is not None and not record and len(a):
            pk3 = IA[a].astype(np.int64) * 10000 + IB[b]
            pos = np.searchsorted(rk_, pk3)
            hit = (pos < len(rk_)) & (rk_[np.minimum(pos, len(rk_) - 1)] == pk3) & ~m
            if hit.any():
                ii = np.nonzero(hit)[0]
                Ta, Tb = A_[a[ii]], Bt[b[ii]]
                ok_ = np.ones(len(ii), bool)
                uq, inv = np.unique(pos[ii], return_inverse=True)
                DW, PW = [], []
                for pq in uq:                               # per turning joint, not per triangle pair
                    g_, d_, p_ = self.spin_ax[pq]
                    R_, t_ = poses[g_]
                    DW.append(R_ @ d_)
                    PW.append(R_ @ p_ + t_)
                DW, PW = np.array(DW)[inv.ravel()], np.array(PW)[inv.ravel()]
                for T_ in (Ta, Tb):
                    n_ = np.cross(T_[:, 1] - T_[:, 0], T_[:, 2] - T_[:, 0])
                    n_ /= np.linalg.norm(n_, axis=1, keepdims=True) + 1e-12
                    c_ = T_.mean(1)
                    tg = np.cross(DW, c_ - PW)
                    ln = np.linalg.norm(tg, axis=1)
                    tg /= ln[:, None] + 1e-12
                    ok_ &= (np.abs((n_ * tg).sum(1)) < 0.2) | (ln < 1e-6)
                m[ii[ok_]] = True
        return m

    def interference(self, poses, record=False):
        """List of (moving_inst, other_inst) pairs that intersect at this pose (initial overlaps ignored)."""
        if _native() is not None:
            import native
            native.share_threads()                       # more threads once other workers are idle
        hits = []
        if record:
            self.init_excl = {}
        # current world axes of pin-type joints (rubbing around a pin is not interference)
        if not hasattr(self, "inst_group"):
            self.inst_group = np.full(len(self.L.inst), -1, dtype=np.int64)
            for g in self.groups:
                for x in self.A["groups"][g]:
                    if x < self.N:
                        self.inst_group[x] = g
        pins = []
        for jj in self.js:
            if jj["kind"] == "R" and not jj["label"].startswith("軸承"):
                R1, t1 = poses[jj["g1"]]
                pins.append((jj["g1"], jj["g2"], R1 @ jj["p"] + t1, R1 @ jj["d"]))
        groups = list(self.geo)
        ss = self.__dict__.setdefault("_ssets", {})                    # static grid: built once per static set
        if id(self.sgeo) not in ss or ss[id(self.sgeo)][0] is not self.sgeo:
            if len(ss) > 3:
                ss.clear()
            ss[id(self.sgeo)] = (self.sgeo, StaticSet(self.sgeo[0]))
        self._sset = ss[id(self.sgeo)][1]
        nS = len(self.sgeo[0])
        sset_use, sT_use, sI_use, sF_use, smap, mnear = self._sset, self.sgeo[0], self.sgeo[1], self.sgeo[2], None, None
        if not record and nS > NEAR_MIN:
            got_near = self._near_static(poses)
            if got_near is not None:
                sset_use, sT_use, sI_use, sF_use, smap, mnear = got_near
        if not record and mnear is None and os.environ.get("KINESIM_OLD_INTERF") != "1":
            return self._interference_merged(poses, groups, pins, nS)
        cur, cmn, cmx = {}, {}, {}
        for g in groups:
            R, t = poses[g]
            T, I, F = self.geo[g]
            W = xform(T, R, t)
            cur[g] = (W, I, F)
            cmn[g], cmx[g] = tri_bounds(W) if len(W) else (np.zeros((0, 3)), np.zeros((0, 3)))
        # all moving triangles in one list, bounds made once: each body is tested against the bodies after it,
        # which were stacked (and their bounds recomputed) once per body before (72 bodies: 72 times)
        _cat = (lambda xs: np.concatenate(xs) if xs else np.zeros(0))
        Wall = np.concatenate([cur[g][0] for g in groups]) if groups else np.zeros((0, 3, 3))
        Iall, Fall = _cat([cur[g][1] for g in groups]), _cat([cur[g][2] for g in groups])
        MNall = np.concatenate([cmn[g] for g in groups]) if groups else np.zeros((0, 3))
        MXall = np.concatenate([cmx[g] for g in groups]) if groups else np.zeros((0, 3))
        gsz = np.array([len(cur[g][0]) for g in groups], dtype=np.int64)
        gend = np.cumsum(gsz)
        for k, g in enumerate(groups):
            A_, IA, FA = cur[g]
            # two moving bodies that have moved exactly alike (a gantry: beam, carriages and toolhead all
            # slide together) are still where they were against each other: nothing new can collide
            # between them, and their touching faces would make the check very slow
            R0, t0 = poses[g]
            # (alike within what the step-by-step solution drifts over a long travel: 0.05 mm)
            keep_h = np.array([record or not (np.abs(poses[h][0] - R0).max() < 1e-4 and np.abs(poses[h][1] - t0).max() < 0.05)
                               for h in groups[k + 1:]], dtype=bool)
            s0 = int(gend[k])
            ie = getattr(self, "init_excl", {}).get(g)
            parts = [(sset_use, sT_use, sI_use, sF_use, 0, None)]
            # index of each kept triangle in the full list of the other bodies (what init_excl was made with)
            if keep_h.all():
                omap = np.arange(len(Wall) - s0)
                if len(omap):
                    parts.append((Wall[s0:], None, Iall[s0:], Fall[s0:], nS, (MNall[s0:], MXall[s0:])))
            else:
                rm = np.repeat(keep_h, gsz[k + 1:])
                omap = np.nonzero(rm)[0]
                if len(omap):
                    parts.append((Wall[s0:][rm], None, Iall[s0:][rm], Fall[s0:][rm], nS, (MNall[s0:][rm], MXall[s0:][rm])))
            got_a, got_b = [], []
            for Bset, Bt, IB, FB, off, bbx in parts:
                if Bt is None:
                    Bt = Bset
                if len(Bt) == 0:
                    continue
                # against the static parts only the moving triangles that are near any of them take part
                amap = mnear.get(g) if (mnear is not None and off == 0) else None
                A_, IA, FA = (cur[g][0][amap], cur[g][1][amap], cur[g][2][amap]) if amap is not None else cur[g]
                abx = (cmn[g][amap], cmx[g][amap]) if amap is not None else (cmn[g], cmx[g])
                if len(A_) == 0:
                    continue

                def excl(a, b, IB=IB, FB=FB, off=off, A_=A_, IA=IA, FA=FA, amap=amap, omap=omap, Bt=Bt):
                    m = self._excl_common(a, b, A_, IA, FA, Bt, IB, FB, poses, pins, record)
                    if ie is not None and not record:
                        bf = smap[b] if (smap is not None and off == 0) else (omap[b] if off else b)   # index in the full lists
                        af = amap[a] if amap is not None else a
                        m |= _member(af.astype(np.int64) * 100_000_000 + (bf + off), ie)
                    return m

                # touching faces are not interference: filter before the early exit decides
                acc = None if record else (lambda a, b, Bt=Bt, A_=A_: penetrating(A_[a], Bt[b]))
                a, b = collide_grid(A_, Bset, excl=excl, first=not record, accept=acc, abox=abx, bbox=bbx)
                if len(a):
                    if amap is not None:
                        a = amap[a]                       # back to this body's full triangle list
                    got_a.append((a, b, Bt, IB, off))
                    if not record:
                        break
            if record:
                keys = [a.astype(np.int64) * 100_000_000 + (b + off) for a, b, _, _, off in got_a]
                self.init_excl[g] = np.unique(np.concatenate(keys)) if keys else np.zeros(0, np.int64)
                rails = getattr(self, "_rail_inst", None)
                for a, b, Bt, IB, off in got_a:
                    dep = crossing_depth(A_[a], Bt[b])
                    pen = penetrating(A_[a], Bt[b])
                    deep = (dep > 1.0) & pen                          # real CAD overlaps, not touching faces
                    if rails:
                        pa_, pb_ = IA[a[pen]].astype(np.int64), IB[b[pen]].astype(np.int64)
                        ra_ = np.isin(pa_, list(rails)); rb_ = np.isin(pb_, list(rails))
                        ks_ = np.r_[pa_[ra_] * 10000 + pb_[ra_], pb_[rb_] * 10000 + pa_[rb_]]
                        if len(ks_):
                            self._rest_pen = np.unique(np.r_[getattr(self, "_rest_pen", np.zeros(0, np.int64)), ks_])
                    self.init_pairs = getattr(self, "init_pairs", []) + \
                        sorted({(int(IA[x]), int(IB[y])) for x, y in zip(a[deep], b[deep])})
                continue
            IAf = cur[g][1]
            for a, b, Bt, IB, off in got_a:
                hits += sorted({(int(IAf[x]), int(IB[y])) for x, y in zip(a, b)})
        return hits

    # ---------- one query per set of bodies that move alike
    _IEM = 100_000_000

    def _local(self, g):
        """a body's own triangles with their bounds (kept until its geometry changes)"""
        c = self.__dict__.setdefault("_loc", {})
        e = c.get(g)
        if e is None or e[0] is not self.geo[g]:
            T, I, F = self.geo[g]
            e = c[g] = (self.geo[g], T, I, F, *(tri_bounds(T) if len(T) else (np.zeros((0, 3)), np.zeros((0, 3)))))
        return e[1:]

    def _global_ie(self, groups, nS):
        """the pairs found touching at rest (init_excl, per body against static + the bodies after it), as one
        key set over a single numbering of all moving triangles"""
        ie_d = getattr(self, "init_excl", None) or {}
        key = (id(ie_d), tuple((g, id(self.geo[g]), id(ie_d.get(g))) for g in groups))
        if getattr(self, "_gie_key", None) == key:
            return self._gie, self._goff
        M = self._IEM
        goff, o = {}, 0
        for g in groups:
            goff[g] = o
            o += len(self.geo[g][0])
        ks = []
        for k, g in enumerate(groups):
            ie = ie_d.get(g)
            if ie is None or not len(ie):
                continue
            a, bb = ie // M, ie % M
            ag = a + goff[g]
            st = bb < nS
            ks.append(ag[st] * M + bb[st])
            if (~st).any():
                base = goff[groups[k + 1]] if k + 1 < len(groups) else o
                bg = bb[~st] - nS + base
                ks.append(ag[~st] * M + nS + bg)
                ks.append(bg * M + nS + ag[~st])
        gie = np.unique(np.concatenate(ks)) if ks else np.zeros(0, np.int64)
        self._gie_key, self._gie, self._goff = key, gie, goff
        return gie, goff

    def _frame_set(self, X):
        """the triangles of a set of bodies that move as one, in their own frame, with grid: built once"""
        c = self.__dict__.setdefault("_fsets", {})
        key = tuple((g, id(self.geo[g])) for g in X["gs"])
        hit = c.get(key)
        if hit is None:
            if len(c) > 6:
                c.pop(next(iter(c)))
            T = X["Ls"][0] if len(X["Ls"]) == 1 else np.concatenate(X["Ls"])
            hit = c[key] = StaticSet(T)
        return hit

    def _interference_merged(self, poses, groups, pins, nS):
        """Same answer as the per-body loop, much less work on big machines.  Bodies that stand exactly alike
        (a printer bed and the 28 bodies bolted to it, a gantry) are one rigid set at this instant: they are
        tested against the static parts as ONE triangle soup in ONE query (was one query per body, each
        recomputing the bounds of all its triangles), and set against set for the rest.  A set that only
        translated keeps its triangle bounds: they are shifted, not recomputed."""
        gie, goff = self._global_ie(groups, nS)
        M = self._IEM
        I3 = np.eye(3)
        clus = []
        for g in groups:
            R, t = poses[g]
            for c in clus:
                if np.abs(c[1] - R).max() < 1e-4 and np.abs(c[2] - t).max() < 0.05:
                    c[0].append(g)
                    break
            else:
                clus.append([[g], R, t])
        cat = (lambda x: x[0] if len(x) == 1 else np.concatenate(x))
        world = []
        for gs, R0, t0 in clus:
            Ts, Ls, Is, Fs, mns, mxs, gl = [], [], [], [], [], [], []
            for g in gs:
                T, I, F, tmn, tmx = self._local(g)
                if not len(T):
                    continue
                R, t = poses[g]
                if np.abs(R - I3).max() < 1e-13:
                    W, mn, mx = T + t, tmn + t, tmx + t
                else:
                    W = xform(T, R, t)
                    mn, mx = tri_bounds(W)
                Ts.append(W); Ls.append(T); Is.append(I); Fs.append(F); mns.append(mn); mxs.append(mx)
                gl.append(np.arange(goff[g], goff[g] + len(T), dtype=np.int64))
            if not Ts:
                world.append(None)
                continue
            world.append(dict(W=cat(Ts), I=cat(Is), F=cat(Fs), mn=cat(mns), mx=cat(mxs), gl=cat(gl),
                              gs=tuple(g for g in gs if len(self.geo[g][0])), R=R0, t=t0, Ls=Ls))
        hits = []

        def query(Aw, Amn, Amx, IA, FA, ag, Bset, Bview, IB, FB, bg, abox=True):
            def excl(a, b):
                m = self._excl_common(a, b, Aw, IA, FA, Bview, IB, FB, poses, pins, False)
                if len(gie):
                    bk = b.astype(np.int64) if bg is None else nS + bg[b]
                    m |= _member(ag[a] * M + bk, gie)
                return m
            acc = (lambda a, b: penetrating(Aw[a], Bview[b]))
            return collide_grid(Aw, Bset, excl=excl, first=True, accept=acc, abox=(Amn, Amx) if abox else None)

        for ci, X in enumerate(world):
            if X is None:
                continue
            # against everything that stands still
            a, b = query(X["W"], X["mn"], X["mx"], X["I"], X["F"], X["gl"], self._sset, self.sgeo[0],
                         self.sgeo[1], self.sgeo[2], None)
            if len(a):
                hits += sorted({(int(X["I"][x]), int(self.sgeo[1][y])) for x, y in zip(a, b)})
                continue
            # against the other moving sets, one pair of sets at a time, in the frame of the bigger set: there
            # it stands still, so its grid (and its copy on the GPU) is made once for the whole sweep and the
            # smaller set is the only thing moved (a printer bed of 1.6 M triangles against its 3 lead screws)
            for Y in world[ci + 1:]:
                if Y is None:
                    continue
                big, small = (Y, X) if len(Y["W"]) >= len(X["W"]) else (X, Y)
                Sb = self._frame_set(big)
                Rb, tb = big["R"], big["t"]
                As = xform(small["W"] - tb, Rb.T)               # world -> frame of the big set
                bview = _InWorld(Sb.B, Rb, tb)                    # the big set's triangles, seen in the world

                def excl(a, b, small=small, big=big, bview=bview):
                    # the rules look at world directions and positions: give them world triangles
                    m = self._excl_common(a, b, small["W"], small["I"], small["F"], bview, big["I"], big["F"],
                                          poses, pins, False)
                    if len(gie):
                        m |= _member(small["gl"][a] * M + nS + big["gl"][b], gie)
                    return m
                acc = (lambda a, b, As=As, Sb=Sb: penetrating(As[a], Sb.B[b]))     # rigid: any frame will do
                a, b = collide_grid(As, Sb, excl=excl, first=True, accept=acc)
                if len(a):
                    if small is X:
                        hits += sorted({(int(X["I"][x]), int(Y["I"][y])) for x, y in zip(a, b)})
                    else:
                        hits += sorted({(int(X["I"][y]), int(Y["I"][x])) for x, y in zip(a, b)})
                    break
        return hits

    def _near_static(self, poses, margin=60.0, cell=20.0):
        """the static triangles that can be reached before the moving bodies have moved `margin` mm.

        Big machines (a printer frame: millions of triangles) made every collision check scan everything
        the motion could ever reach.  The moving triangles are put into 20 mm cells, the cells grown by the
        margin, and only static triangles in those cells are kept.  Until some moving point has travelled
        `margin` (bounded from each body's pose change and bounding sphere), nothing else can be touched,
        so the result is exactly the same as checking all.  Then the subset is rebuilt."""
        st = self.__dict__.get("_near")
        if self.__dict__.get("_near_off"):
            return None
        if st is not None and st["sgeo"] is self.sgeo:
            far = 0.0
            for g, (c, r) in st["sph"].items():
                R, t = poses[g]
                R0, t0 = st["poses"][g]
                dR = R @ R0.T                                   # change of pose since the subset was built
                dt = t - dR @ t0
                cw = R0 @ c + t0                                # sphere centre at the reference pose
                far = max(far, float(np.linalg.norm(dR @ cw + dt - cw) + np.linalg.norm(dR - np.eye(3)) * r))
            if far < margin - 1e-6:
                st["used"] += 1
                return st["set"]
            # big steps (a long arm turning): the subset would be rebuilt at nearly every check, which costs
            # more than it saves -> plain full checks for this sweep
            if st["used"] < 3:
                self._near_off = True
                return None
        # rebuild at the current pose
        cells = []
        sph = {}
        for g in self.geo:
            R, t = poses[g]
            T = self.geo[g][0]
            if not len(T):
                continue
            W = xform(T, R, t)
            V = self.geo[g][0].reshape(-1, 3)
            c = V.mean(0)
            sph[g] = (c, float(np.linalg.norm(V - c, axis=1).max()))
            wmn_, wmx_ = tri_bounds(W)
            lo = np.floor(wmn_ / cell).astype(np.int64)
            hi = np.floor(wmx_ / cell).astype(np.int64)
            for dx in range(int((hi - lo)[:, 0].max()) + 1):
                for dy in range(int((hi - lo)[:, 1].max()) + 1):
                    for dz in range(int((hi - lo)[:, 2].max()) + 1):
                        q = lo + [dx, dy, dz]
                        k = np.all(q <= hi, axis=1)
                        cells.append(q[k])
        if not cells:
            return None
        occ = np.unique(np.vstack(cells), axis=0)
        grow = int(np.ceil(margin / cell)) + 1
        ST = self.sgeo[0]
        slo = np.floor(ST.min(1) / cell).astype(np.int64) - grow
        shi = np.floor(ST.max(1) / cell).astype(np.int64) + grow
        # a static triangle is kept when its grown cell box contains an occupied cell
        key = lambda q: (q[:, 0] * 2_000_003 + q[:, 1]) * 2_000_003 + q[:, 2]
        occk = np.unique(key(occ + 1_000_000))
        keep = np.zeros(len(ST), bool)
        ext = shi - slo
        small = np.all(ext <= 2 * grow + 3, axis=1)
        idx = np.nonzero(small)[0]
        for dx in range(int(ext[idx, 0].max()) + 1 if len(idx) else 0):
            for dy in range(int(ext[idx, 1].max()) + 1):
                for dz in range(int(ext[idx, 2].max()) + 1):
                    q = slo[idx] + [dx, dy, dz]
                    ok = np.all(q <= shi[idx], axis=1)
                    hit = ok & np.isin(key(q + 1_000_000), occk, assume_unique=False)
                    keep[idx[hit]] = True
        big = np.nonzero(~small)[0]                     # long triangles: test their box against the occupied cells
        if len(big):
            for i in big:
                inb = np.all((occ >= slo[i]) & (occ <= shi[i]), axis=1)
                keep[i] = bool(inb.any())
        smap = np.nonzero(keep)[0]
        # and the other way round: moving triangles near no static triangle cannot touch one either
        Sk = ST[smap]
        socc = np.unique(np.vstack([np.floor(Sk.min(1) / cell).astype(np.int64), np.floor(Sk.max(1) / cell).astype(np.int64)]), axis=0) if len(Sk) else np.zeros((0, 3), np.int64)
        soccg = set()
        if len(socc):
            for dx in range(-grow, grow + 1):
                for dy in range(-grow, grow + 1):
                    for dz in range(-grow, grow + 1):
                        soccg.update(key(socc + [dx, dy, dz] + 1_000_000).tolist())
        soccg = np.array(sorted(soccg), dtype=np.int64)
        mnear = {}
        for g in self.geo:
            R, t = poses[g]
            T = self.geo[g][0]
            if not len(T):
                mnear[g] = np.zeros(0, np.int64)
                continue
            W = xform(T, R, t)
            wmn_, wmx_ = tri_bounds(W)
            lo = np.floor(wmn_ / cell).astype(np.int64)
            hi = np.floor(wmx_ / cell).astype(np.int64)
            km = np.zeros(len(T), bool)
            for dx in range(int((hi - lo)[:, 0].max()) + 1):
                for dy in range(int((hi - lo)[:, 1].max()) + 1):
                    for dz in range(int((hi - lo)[:, 2].max()) + 1):
                        q = lo + [dx, dy, dz]
                        ok = np.all(q <= hi, axis=1)
                        km |= ok & np.isin(key(q + 1_000_000), soccg)
            mnear[g] = np.nonzero(km)[0]
        sub = (StaticSet(ST[smap]) if len(smap) else StaticSet(ST[:0]), ST[smap], self.sgeo[1][smap], self.sgeo[2][smap], smap, mnear)
        self._near = {"sgeo": self.sgeo, "sph": sph, "poses": {g: (np.array(p[0]), np.array(p[1])) for g, p in poses.items()},
                      "set": sub, "used": 0}
        return sub

    _SNAP = ("mov_inst", "static_inst", "geo", "sgeo", "init_excl", "init_pairs", "excl_keys")

    def _snapshot(self):
        import copy
        return {k: copy.copy(getattr(self, k, None)) for k in self._SNAP}

    def _apply(self, snap):
        for k, v in snap.items():
            setattr(self, k, v)

    def _long_face(self, i, f, d):
        """face f of part i runs at least 80 % of the part's length along d"""
        c = self.__dict__.setdefault("_lf_cache", {})
        key = (i, tuple(np.round(d, 3)))
        if key not in c:
            T = self.L.world_tris(i)
            tf = np.asarray(self.L.tri_face[self.L.inst[i][2]])
            pr = T @ d
            lo_, hi_ = pr.min(1), pr.max(1)
            n_ = int(tf.max()) + 1 if len(tf) else 0
            flo = np.full(n_, np.inf); fhi = np.full(n_, -np.inf)
            np.minimum.at(flo, tf, lo_); np.maximum.at(fhi, tf, hi_)
            full = pr.max() - pr.min()
            c[key] = (fhi - flo) >= 0.8 * full
        ok = c[key]
        return bool(ok[f]) if 0 <= f < len(ok) else False

    def _end_face(self, i, f, d):
        """face f of part i lies at one end of the part along d (within 1 mm of its first or last point)"""
        c = self.__dict__.setdefault("_ef_cache", {})
        key = (i, tuple(np.round(d, 3)))
        if key not in c:
            T = self.L.world_tris(i)
            tf = np.asarray(self.L.tri_face[self.L.inst[i][2]])
            pr = T @ d
            lo_, hi_ = pr.min(1), pr.max(1)
            n_ = int(tf.max()) + 1 if len(tf) else 0
            flo = np.full(n_, np.inf); fhi = np.full(n_, -np.inf)
            np.minimum.at(flo, tf, lo_); np.maximum.at(fhi, tf, hi_)
            c[key] = (flo <= pr.min() + 1.0) | (fhi >= pr.max() - 1.0)
        ok = c[key]
        return bool(ok[f]) if 0 <= f < len(ok) else True

    def sweep(self, step, smax, log=print):
        poses0 = {g: (np.eye(3), np.zeros(3)) for g in self.groups}
        x = self.solve_twist(poses0)
        if x is None:
            return None
        tw = x.reshape(-1, 6)
        mag = np.linalg.norm(tw[:, :3], axis=1) * self.Lsc + np.linalg.norm(tw[:, 3:], axis=1)
        moving = [self.groups[k] for k in np.nonzero(mag > 1e-6 * mag.max())[0]]
        self.setup_geometry(moving)
        if hasattr(self, "post_setup") and self._setup_fresh:
            self.post_setup(self)
        # never test a cylinder rod against its own barrel (telescoping by design)
        self.skip_pairs = set()
        for a_, b_ in self.A.get("ignore_pairs", []):         # the user said this stop is not there
            self.skip_pairs |= {(int(a_), int(b_)), (int(b_), int(a_))}
        # (only the parts fitted into each other round: a slide cylinder's table runs into the body's end, that
        #  stop is real; a rod's stroke ends come from the piston's place in the bore, cylinders.geometry)
        for jj in self.js:
            if jj["kind"] == "P" and "cylinder" in jj.get("label", ""):
                ga = [x for x in self.A["groups"][jj["g1"]] if x < self.N]
                gb = [x for x in self.A["groups"][jj["g2"]] if x < self.N]
                round_ = set()
                for key in jj.get("keys", []):
                    c_ = self.res.get(key) if len(key) == 2 else None
                    if c_ is None:
                        continue
                    ki = [self.L.mesh[self.L.inst[key[0]][2]][2][f]["kind"] for f in c_["faces_i"]] if key[0] < self.N else []
                    kj = [self.L.mesh[self.L.inst[key[1]][2]][2][f]["kind"] for f in c_["faces_j"]] if key[1] < self.N else []
                    if "cylinder" in ki and "cylinder" in kj:
                        round_ |= {(int(key[0]), int(key[1])), (int(key[1]), int(key[0]))}
                if round_ or not jj.get("keys"):
                    self.skip_pairs |= ({(a, b) for a in ga for b in gb} | {(b, a) for a in ga for b in gb}) if not jj.get("keys") else round_
        # belts: drawn in one position they cannot follow the motion, but the bodies a belt runs over or is
        # clamped to (pulleys, idlers, the carriage it pulls) move together with it.  Those bodies never count
        # as hitting the belt; anything else that runs into a belt does (a bed rising into the belt path).
        BELT_ = re.compile(r"belt|皮帶|皮带|同步带|同步帶", re.I)
        belts = [i for i in range(self.N) if BELT_.search(str(self.L.names[i]))]
        if belts:
            gid = self.__dict__.get("_gid_of")
            if gid is None:
                gid = {}
                for g_, xs in self.A["groups"].items():
                    for q_ in xs:
                        gid[q_] = g_
                self._gid_of = gid
            bs = set(belts)
            for (i, k) in self.res:
                if i in bs or k in bs:
                    b_, o = (i, k) if i in bs else (k, i)
                    for q_ in self.A["groups"].get(gid.get(o), [o]):
                        if q_ < self.N:
                            self.skip_pairs |= {(b_, q_), (q_, b_)}
        # a lead screw turning in its nut: the thread surfaces slide over each other by design
        for jj in self.js:
            if jj["kind"] == "H":
                ga = [x for x in self.A["groups"][jj["g1"]] if x < self.N]
                gb = [x for x in self.A["groups"][jj["g2"]] if x < self.N]
                self.skip_pairs |= {(a, b) for a in ga for b in gb} | {(b, a) for a in ga for b in gb}
        # a carriage running on its rail (linear guide): the faces they touch along the rail are the guide
        # itself; contact sampling sees only some of them, so the whole part pairs are left out
        for jj in self.js:
            if jj["kind"] == "P" and "導軌" in jj.get("label", ""):
                for key in jj.get("keys", []):
                    if len(key) == 2:
                        self.skip_pairs |= {(key[0], key[1]), (key[1], key[0])}
        # a named linear rail (MGN12, HGR20, 線軌): every face of it that runs along the slide is guide
        # surface, even when the mounting holes cut its top into short pieces (the carriage body, end caps,
        # seals and grease nipples of an MGN12 drawn as 9 solids used to "hit" those pieces one after the
        # other).  Its faces across the slide (a stop, the rail end) still count.
        self._rail_inst = {i for i in range(self.N) if RAIL.search(str(self.L.names[i]))}
        self._rest_pen = np.zeros(0, np.int64)     # (rail, part) pairs sunk into each other at rest
        if self._rail_inst:
            gid = self.__dict__.get("_gid_of")
            if gid is None:
                gid = {q_: g_ for g_, xs in self.A["groups"].items() for q_ in xs}
                self._gid_of = gid
            pjs = {frozenset((jj["g1"], jj["g2"])) for jj in self.js if jj["kind"] == "P"}
            ks_ = []
            for (i, k) in self.res:
                if i >= self.N or k >= self.N or frozenset((gid.get(i), gid.get(k))) not in pjs:
                    continue
                for r_, o_ in ((i, k), (k, i)):
                    if r_ in self._rail_inst and o_ not in self._rail_inst:
                        try:
                            Tr = subdivide(self.L.world_tris(r_), 30.0)[0]
                            To = subdivide(self.L.world_tris(o_), 30.0)[0]
                            a_, b_ = collide_grid(To, Tr, first=False)
                            if len(a_) and penetrating(To[a_], Tr[b_]).any():
                                ks_.append(r_ * 10000 + o_)
                        except Exception:
                            pass
            if ks_:
                self._rest_pen = np.unique(np.array(ks_, np.int64))
        # any other slide (a carriage on its rail, a block in a guide): the faces that run along the slide
        # direction rub on each other by design and the sampled contacts cannot tell exactly where the
        # profile is; a triangle pair where both faces are parallel to the slide direction is not a hit.
        # A stop is still found: the stop face and the end face of the slider face along the motion.
        sk, sd = [], []
        pj = {}
        for jj in self.js:
            # (a cylindrical fit slides too: a linear bearing on its rod, the rod clamped in the frame)
            if jj["kind"] in ("P", "C") and "cylinder" not in jj.get("label", ""):
                pj.setdefault(frozenset((jj["g1"], jj["g2"])), jj)
        if pj:
            gid = self.__dict__.get("_gid_of")
            if gid is None:
                gid = {q_: g_ for g_, xs in self.A["groups"].items() for q_ in xs}
                self._gid_of = gid
            for (i, k) in self.res:                  # every touching part pair across a slide
                jj = pj.get(frozenset((gid.get(i), gid.get(k))))
                if jj is not None and i < self.N and k < self.N:
                    d_ = np.asarray(jj["d"], float)
                    ext = lambda q_: float((self.L.hi[q_] - self.L.lo[q_]) @ np.abs(d_))
                    for x_, y_ in ((i, k), (k, i)):
                        # the guide is the longer of the two along the slide (the rail, not the carriage)
                        sk.append(x_ * 10000 + y_); sd.append((jj["g1"], d_, ext(y_) >= ext(x_)))
        if sk:
            o_ = np.argsort(sk)
            self.slide_keys = np.asarray(sk, np.int64)[o_]
            self.slide_dir = [sd[k] for k in o_]
        else:
            self.slide_keys = None
        # likewise across a turning joint (two idlers stacked on one pin, a pulley against its washer): faces
        # that are round about the axis (rims, flat faces across the axis) slide over each other by design.
        # A stop (a tab, a lever hitting a pin) faces round the axis and still counts.
        rk, rd = [], []
        rj = {}
        for jj in self.js:
            if jj["kind"] in ("R", "C"):
                rj.setdefault(frozenset((jj["g1"], jj["g2"])), jj)
        if rj:
            gid = self.__dict__.get("_gid_of")
            if gid is None:
                gid = {q_: g_ for g_, xs in self.A["groups"].items() for q_ in xs}
                self._gid_of = gid
            axes = {}                              # group -> its turning axes
            for jj in rj.values():
                for g_ in (jj["g1"], jj["g2"]):
                    axes.setdefault(g_, []).append(jj)

            def coax(ga, gb):                      # two bodies turning on one pin (stacked idlers)
                for ja in axes.get(ga, []):
                    da, pa = np.asarray(ja["d"], float), np.asarray(ja["p"], float)
                    for jb in axes.get(gb, []):
                        db, pb = np.asarray(jb["d"], float), np.asarray(jb["p"], float)
                        w_ = pb - pa
                        if abs(da @ db) > 0.999 and np.linalg.norm(w_ - (w_ @ da) * da) < 0.5:
                            return ja
                return None
            # two bodies each turning on the same pin (stacked idlers, a pulley and its spacer): side by side
            # by design, they never stop each other (they need not even be in the contact list)
            ag = [g_ for g_ in axes if g_ in self.idx]
            for a_ in range(len(ag)):
                for b_ in range(a_ + 1, len(ag)):
                    if rj.get(frozenset((ag[a_], ag[b_]))) is None and coax(ag[a_], ag[b_]) is not None:
                        for x_ in self.A["groups"][ag[a_]]:
                            for y_ in self.A["groups"][ag[b_]]:
                                if x_ < self.N and y_ < self.N:
                                    self.skip_pairs |= {(x_, y_), (y_, x_)}
            for (i, k) in self.res:
                if i >= self.N or k >= self.N or gid.get(i) == gid.get(k):
                    continue
                jj = rj.get(frozenset((gid.get(i), gid.get(k))))
                if jj is None and coax(gid.get(i), gid.get(k)) is not None:
                    # two bodies each turning on the same pin, touching (stacked idlers, a pulley and its
                    # spacer): side by side by design, they never stop each other
                    self.skip_pairs |= {(i, k), (k, i)}
                    continue
                if jj is not None:
                    for x_, y_ in ((i, k), (k, i)):
                        rk.append(x_ * 10000 + y_); rd.append((jj["g1"], np.asarray(jj["d"], float), np.asarray(jj["p"], float)))
        if rk:
            o_ = np.argsort(rk)
            self.spin_keys = np.asarray(rk, np.int64)[o_]
            self.spin_ax = [rd[k] for k in o_]
        else:
            self.spin_keys = None
        # joints held still during this sweep (the other drivers): the two bodies stay put against each other
        # (a switch plunger on the bed rides with the bed), so they are not checked against each other
        for lj in getattr(self, "locks", []):
            gr = self.gang_rate(lj) if hasattr(self, "gang_rate") else 0.0
            if gr == 0.0 and lj["g1"] in moving and lj["g2"] in moving:
                for x_ in self.A["groups"][lj["g1"]]:
                    for y_ in self.A["groups"][lj["g2"]]:
                        if x_ < self.N and y_ < self.N:
                            self.skip_pairs |= {(x_, y_), (y_, x_)}
        # bearings rotate internally by design: skip them against parts that touch / overlap them at rest
        bears = set(self.A["bear"].keys())
        for (i, k) in self.res:
            if i in bears or k in bears:
                self.skip_pairs |= {(i, k), (k, i)}
        self.init_pairs = []
        self.interference(poses0, record=True)
        for a, b in self.init_pairs:
            self.skip_pairs |= {(a, b), (b, a)}      # pre-existing CAD overlaps are reported, not re-detected
        # workpieces resting on / clamped by a moving group are carried as payload (contact, not only overlap)
        wp = re.compile(r"桶(?!轮)|barrel|drum|工件")
        touch = set(self.init_pairs) | {(i, k) for (i, k) in self.res} | {(k, i) for (i, k) in self.res}
        cand = {}                                     # workpiece -> {group: (support from below, contact points)}
        upv = np.array([0.0, 1.0, 0.0])
        for a, b in touch:
            for g, insts in self.mov_inst.items():
                if a in insts and b in self.static_inst and wp.search(self.L.names[b]):
                    c = self.res.get((a, b)) or self.res.get((b, a)) or {}
                    if "P" in c:
                        N_ = c["N"] if (a, b) in self.res else c["Nb"]      # normal out of the moving part
                        sup, n = float(np.mean(N_ @ upv)), len(N_)
                    else:
                        sup, n = 0.0, 1
                    s0, n0 = cand.setdefault(b, {}).get(g, (-9.0, 0))
                    cand[b][g] = (max(s0, sup), n0 + n)
        carry = {}
        for b, gs in cand.items():
            # the body holding it from below carries it; otherwise the one with the largest contact
            g = max(gs, key=lambda k: (gs[k][0] > 0.5, gs[k][1]))
            carry.setdefault(g, set()).add(b)
        # how each touching workpiece reacts per direction: pushed along, follows by gravity, or left behind
        up = np.array([0.0, 1.0, 0.0])
        tw0 = x.reshape(-1, 6)
        modes = {"+": {}, "-": {}}
        for g, bs in carry.items():
            if not self.mov_inst.get(g):
                continue
            w_, v_ = tw0[self.idx[g], :3], tw0[self.idx[g], 3:]
            for b in bs:
                Ps, Ns = [], []
                for a in self.mov_inst[g]:
                    if (a, b) in self.res and "P" in self.res[(a, b)]:
                        c = self.res[(a, b)]
                        Ps.append(c["P"]); Ns.append(c["N"])           # points on a, normal out of a (into b)
                    elif (b, a) in self.res and "Pb" in self.res[(b, a)]:
                        c = self.res[(b, a)]
                        Ps.append(c["Pb"]); Ns.append(c["Nb"])
                if Ps:
                    P_, N_ = np.vstack(Ps), np.vstack(Ns)
                else:                                                   # no contact sample: centre to centre
                    ca = np.mean([(self.L.lo[a] + self.L.hi[a]) / 2 for a in self.mov_inst[g]], 0)
                    cb = (self.L.lo[b] + self.L.hi[b]) / 2
                    P_, N_ = ca[None], ((cb - ca) / max(np.linalg.norm(cb - ca), 1e-9))[None]
                if self.j["kind"] == "R" and len(P_) > 2:
                    # a roller turning under the workpiece does not take it round with it
                    pj, dj = np.asarray(self.j["p"], float), np.asarray(self.j["d"], float)
                    dj = dj / np.linalg.norm(dj)
                    q = P_ - pj
                    rad = np.linalg.norm(q - np.outer(q @ dj, dj), axis=1)
                    if rad.std() < 0.5 and np.abs(N_ @ dj).mean() < 0.1:
                        continue
                vel = v_[None] + np.cross(w_[None], P_)
                push = float(np.mean(np.einsum("ij,ij->i", vel, N_)))
                vup = float(np.mean(vel @ up))
                vn = float(np.mean(np.linalg.norm(vel, axis=1))) + 1e-12
                support = float(np.mean(N_ @ up)) > 0.5                 # the moving part holds it from below
                for key, sg in (("+", 1.0), ("-", -1.0)):
                    if support and sg * vup < -0.2 * vn:
                        modes[key][b] = (g, "follow")      # lowered: follows by gravity until it lands
                    elif support or sg * push > 1e-9:
                        modes[key][b] = (g, "push")        # lifted, carried on top (friction) or pushed
        snap_plain = self._snapshot()
        snap_carry = None
        if carry:
            self.payload = sorted({b for bs in carry.values() for b in bs})
            pay = set(self.payload)
            for g, bs in carry.items():
                self.mov_inst[g] = self.mov_inst[g] + sorted(bs)
            self.static_inst = [i for i in self.static_inst if i not in pay]
            self.geo = {g: self._pack(v) for g, v in self.mov_inst.items()}
            self.sgeo = self._pack_static(self.static_inst)
            # a carried workpiece must not inherit "touching at rest" exclusions (pressing it into the
            # rollers below has to be detected)
            ek = self.excl_keys
            ki, kk = ek // 4096 ** 3, (ek // 4096) % 4096
            self.excl_keys = ek[~(np.isin(ki, list(pay)) | np.isin(kk, list(pay)))]
            self.init_pairs = []
            self.interference(poses0, record=True)
            for a, b in self.init_pairs:              # pre-existing CAD overlaps (incl. a drum sunk into rollers)
                self.skip_pairs |= {(a, b), (b, a)}
            snap_carry = self._snapshot()
            self._apply(snap_plain)
        out = {"initial": snap_plain["init_pairs"], "payload": {}}

        def release(poses):
            """set the carried workpiece down where it is now: it becomes static at its current pose"""
            pay = set(self.payload)
            geo, (sT, sI, sF) = dict(self.geo), self.sgeo
            for g in list(geo):
                T, I, F = geo[g]
                m = np.isin(I, list(pay))
                if m.any():
                    R, t = poses[g]
                    sT, sI, sF = np.vstack([sT, T[m] @ R.T + t]), np.concatenate([sI, I[m]]), np.concatenate([sF, F[m]])
                    geo[g] = (T[~m], I[~m], F[~m])
                    if getattr(self, "init_excl", None) and g in self.init_excl:
                        self.init_excl = dict(self.init_excl)
                        self.init_excl[g] = np.zeros(0, np.int64)
            self.geo, self.sgeo = geo, (sT, sI, sF)

        WPR = re.compile(r"桶(?!轮)|barrel|drum|工件")
        up_ = np.array([0.0, 1.0, 0.0])

        def pickup(poses, h):
            """a moving part runs into a resting workpiece from below / behind: it takes it along from now on"""
            sT, sI, sF = self.sgeo
            got = {}
            for a, b in h:
                g = next((g for g, xs in self.mov_inst.items() if a in xs), None)
                if g is not None:
                    got.setdefault(b, g)
            geo = dict(self.geo)
            for b, g in got.items():
                m = sI == b
                R, t = poses[g]
                Tl = (sT[m] - t) @ R                               # world -> body frame at this pose
                T, I, F = geo[g]
                geo[g] = (np.vstack([T, Tl]), np.concatenate([I, sI[m]]), np.concatenate([F, sF[m]]))
                sT, sI, sF = sT[~m], sI[~m], sF[~m]
                self.mov_inst[g] = self.mov_inst[g] + [b]
            self.geo, self.sgeo = geo, (sT, sI, sF)
            self.init_excl = {g: np.zeros(0, np.int64) for g in self.geo}
            return got

        def run_dir(sgn, smax, carrying, can_release=True):
            poses = dict(poses0)
            s, res, rel, pick = 0.0, None, None, None
            snap_dir = self._snapshot()
            t_end = time.time() + float(os.environ.get("KINESIM_SWEEP_BUDGET", "300"))
            while abs(s) < smax - 1e-9:
                if time.time() > t_end:
                    # a sweep that would take very long (a huge mechanism, a motion that needs tiny steps):
                    # stop here and say how far it got, instead of holding up the whole job
                    res = {"limit": s, "reason": "timeout", "pose": poses}
                    break
                ds = min(step, smax - abs(s)) * sgn
                r = self.step(poses, np.radians(ds) if self.j["kind"] == "R" else ds)
                if r is None:
                    res = {"limit": s, "reason": "locked"}
                    break
                newp, _ = r
                h = self.interference(newp)
                if h:
                    # bisection between s and s+ds
                    lo_p, lo_s, hi_s = poses, s, s + ds
                    for _ in range(5):
                        mid_s = (lo_s + hi_s) / 2
                        rr = self.step(lo_p, np.radians(mid_s - lo_s) if self.j["kind"] == "R" else mid_s - lo_s)
                        if rr is None:
                            break
                        hm = self.interference(rr[0])
                        if hm:
                            hi_s, h = mid_s, hm
                        else:
                            lo_s, lo_p = mid_s, rr[0]
                    pay = set(getattr(self, "payload", []))
                    if carrying and can_release and rel is None and all(a in pay for a, b in h):
                        # the workpiece lands on something: put it down there and keep moving without it
                        release(lo_p)
                        rel = {"s": float(lo_s), "on": sorted({int(b) for a, b in h}),
                               "pose": {int(g): (lo_p[g][0].tolist(), lo_p[g][1].tolist()) for g in lo_p}}
                        carrying = False
                        poses, s = lo_p, lo_s
                        continue
                    wp_only = all(WPR.search(self.L.names[b]) and not any(b in xs for xs in self.mov_inst.values())
                                  for a, b in h)
                    if pick is None and rel is None and wp_only:
                        got = pickup(lo_p, h)
                        if got:
                            pick = {"s": float(lo_s), "ids": sorted(int(b) for b in got),
                                    "groups": {int(g): [int(b) for b, gg in got.items() if gg == g] for g in set(got.values())},
                                    "pose": {int(g): (lo_p[g][0].tolist(), lo_p[g][1].tolist()) for g in lo_p}}
                            poses, s = lo_p, lo_s
                            continue
                    res = {"limit": lo_s, "reason": "hit", "with": h, "pose": lo_p}
                    break
                poses, s = newp, s + ds
            res = res or {"limit": s, "reason": "free", "pose": poses}
            res["release"] = rel
            res["pickup"] = pick
            if pick is not None:
                self._apply(snap_dir)
            return res

        # the two directions of a slide are independent: run them side by side in two threads of this worker
        # (same geometry in memory; numpy and the GPU kernels release the interpreter lock).  Only when the
        # pose at s is a pure function of s (closed-form or constant-twist motion) and nothing can be picked
        # up or set down, so the two runs share no changing state.
        two = (self.j["kind"] != "R" and snap_carry is None and os.environ.get("KINESIM_DIR_THREADS", "1") == "1"
               and (getattr(self, "_tree", None) is not None or getattr(self, "_const", None) is not None)
               and not any(WPR.search(str(self.L.names[b])) for b in self.static_inst if b < self.N))
        if two:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(2) as ex_:
                fu = {k_: ex_.submit(run_dir, sg_, smax, False) for k_, sg_ in (("+", 1), ("-", -1))}
                for k_ in ("+", "-"):
                    out[k_] = fu[k_].result()
            if out["+"].get("pickup") or out["-"].get("pickup"):
                two = False                            # cannot happen (no workpieces), but never trust it
        for sgn in (() if two else (+1, -1)):
            key = "+" if sgn > 0 else "-"
            md = modes[key] if snap_carry is not None else {}
            if md:
                # carry config limited to the workpieces that go along in this direction
                self._apply(snap_carry)
                drop = [b for b in self.payload if b not in md]
                if drop:
                    rel_poses = {g: (np.eye(3), np.zeros(3)) for g in self.groups}
                    keep = self.payload
                    self.payload = drop
                    release(rel_poses)                    # left behind: static at rest pose
                    self.payload = [b for b in keep if b in md]
                follow = any(m_ == "follow" for _, m_ in md.values())
                r = run_dir(sgn, smax, True, can_release=follow)
                rel = r.get("release")
                if not (rel is not None and abs(rel["s"]) < 1e-9):
                    grp = {}
                    for b, (g, _) in md.items():
                        grp.setdefault(int(g), []).append(int(b))
                    out["payload"][key] = {"groups": grp, "release": rel,
                                           "mode": sorted({m_ for _, m_ in md.values()})}
                self.payload = sorted(set(self.payload) | set(drop))
                self._apply(snap_plain)
            else:
                r = run_dir(sgn, smax, False)
            if r.get("pickup"):
                pk = r["pickup"]
                out["payload"].setdefault(key, {"groups": {}, "release": None, "mode": []})
                for g, bs in pk["groups"].items():
                    out["payload"][key]["groups"].setdefault(g, [])
                    out["payload"][key]["groups"][g] += [b for b in bs if b not in out["payload"][key]["groups"][g]]
                out["payload"][key]["pickup"] = {"s": pk["s"], "pose": pk["pose"], "ids": pk["ids"]}
                out["payload"][key]["mode"] = sorted(set(out["payload"][key]["mode"]) | {"pickup"})
            out[key] = r
            if self.j["kind"] == "R" and sgn > 0 and out["+"]["reason"] == "free" and abs(out["+"]["limit"]) >= 360 - 1e-6:
                out["-"] = {"limit": -360.0, "reason": "free", "pose": poses0}
                break
            if self.j["kind"] == "R" and sgn > 0:
                smax = 360 - abs(out["+"]["limit"])
        out["moving"] = moving
        return out

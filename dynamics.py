"""Rigid-body dynamics of workpieces in a work cycle (self-written, no physics library).

The mechanism is driven kinematically (cylinders follow their schedule); the workpiece (e.g. a drum) is a
free rigid body with mass, inertia, gravity and friction, pushed around by contact with the moving
mechanism and the fixed surroundings.

  * shape:      the workpiece is a solid cylinder fitted to its mesh (radius, height, axis)
  * contact:    surface points of every nearby part (sampled every ~15 mm, moving with their body) that
                get inside the cylinder produce a penalty force  f = k*depth - c*separation_speed  along
                the cylinder's surface normal, plus Coulomb friction (regularised: sticks below mu*f)
  * integration: semi-implicit Euler, dt = 0.5 ms, SI units inside (m, kg, s, N)

Output: poses of the mechanism bodies and of the workpiece at 30 frames/s, plus a summary
(max tilt, slip on the carrier, peak contact force, final position, falls).
"""
import os
import pickle
import sys

import numpy as np
from scipy.spatial import cKDTree

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from mechanism import subdivide, mobility       # noqa: E402

G = np.array([0.0, -9.81, 0.0])                 # m/s^2, layout is y-up

PARAMS = dict(mass=230.0,          # kg  (200 L drum, full)
              mu=0.25,             # friction coefficient, HDPE drum on steel (0.2-0.3)
              mu_roll=0.02,        # rolling resistance of free conveyor rollers
              k=6.0e4,             # N/m per contact point
              c=250.0,             # N s/m per contact point
              kt=4.0e3,            # N s/m tangential (stick) regularisation
              dt=5e-4,             # s
              t_clamp=1.0, t_lift=2.0, t_settle=0.6,   # s
              fps=30)


def _rot(w, ang):
    n = np.linalg.norm(w)
    if n < 1e-15:
        return np.eye(3)
    k = w / n
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def _slerp_pose(p0, p1, u):
    R0, t0 = np.asarray(p0[0]), np.asarray(p0[1])
    R1, t1 = np.asarray(p1[0]), np.asarray(p1[1])
    Rd = R1 @ R0.T
    ang = np.arccos(np.clip((np.trace(Rd) - 1) / 2, -1, 1))
    if ang < 1e-12:
        R = R0
    else:
        w = np.array([Rd[2, 1] - Rd[1, 2], Rd[0, 2] - Rd[2, 0], Rd[1, 0] - Rd[0, 1]]) / (2 * np.sin(ang))
        R = _rot(w, ang * u) @ R0
    return R, (1 - u) * t0 + u * t1


def fit_cylinder(L, inst):
    """solid cylinder fitted to a drum-like mesh: (centre world [mm], axis world, radius mm, height mm)"""
    V = L.mesh[L.inst[inst][2]][0]
    M = L.inst[inst][3]
    ext = V.max(0) - V.min(0)
    # the axis is the extent that differs from the other two
    k = int(np.argmax([abs(ext[i] - np.mean(np.delete(ext, i))) for i in range(3)]))
    others = [i for i in range(3) if i != k]
    R = float(np.mean(ext[others])) / 2
    H = float(ext[k])
    cen = (V.max(0) + V.min(0)) / 2
    ax = np.zeros(3)
    ax[k] = 1.0
    perm = np.zeros((3, 3))
    perm[:, 2] = ax
    perm[:, 0] = np.eye(3)[others[0]]
    perm[:, 1] = np.cross(perm[:, 2], perm[:, 0])
    Q0 = M[:3, :3] @ perm                        # body frame (z = cylinder axis) in world
    c0 = M[:3, :3] @ cen + M[:3, 3]
    return c0, Q0, R, H


class Collider:
    """surface points of a body in its rest (drawn) pose, with a KD-tree for neighbourhood queries.
    roll: optional per-instance axis of a free conveyor roller (rolling direction has almost no friction)"""
    def __init__(self, tris, spacing=15.0, labels=None, roll=None):
        if len(tris):
            lab = labels if labels is not None else np.zeros(len(tris), np.int64)
            T, Lb = subdivide(tris, spacing, lab)
        else:
            T, Lb = np.zeros((0, 3, 3)), np.zeros(0, np.int64)
        P = np.vstack([T.reshape(-1, 3), T.mean(1)]) if len(T) else np.zeros((0, 3))
        PL = np.concatenate([np.repeat(Lb, 3), Lb]) if len(T) else np.zeros(0, np.int64)
        # ~2 mm de-duplication.  The three cell numbers are packed into one integer: sorting rows of
        # three floats (np.unique(axis=0)) took as long as the rest of the set-up together.
        if len(P):
            ci = np.round(P / 2.0).astype(np.int64)
            ci -= ci.min(0)
            sh = [int(v).bit_length() for v in ci.max(0)]
            if sum(sh) < 63:
                _, ui = np.unique((ci[:, 0] << (sh[1] + sh[2])) | (ci[:, 1] << sh[2]) | ci[:, 2], return_index=True)
            else:
                _, ui = np.unique(ci, axis=0, return_index=True)
        else:
            ui = np.zeros(0, np.int64)
        self.P = P[ui] / 1000.0                                      # metres
        self.lab = PL[ui]
        self.ax = np.zeros_like(self.P)
        if roll:
            for i, a in roll.items():
                self.ax[self.lab == i] = a
        self.tree = cKDTree(self.P) if len(self.P) else None
        self.ignore = None

    def subset(self, keep):
        self.P, self.lab, self.ax = self.P[keep], self.lab[keep], self.ax[keep]
        self.tree = cKDTree(self.P) if len(self.P) else None


def pack_par(Rg, tg, Rn, tn, c, Q, v, w, Rm, Hm, prm, dt, static):
    """the numbers one contact-force evaluation needs, in the order the GPU kernel reads them"""
    return np.r_[np.ravel(Rg), tg, np.ravel(Rn), tn, c, np.ravel(Q), v, w, Rm, Hm, prm["k"], prm["c"], prm["kt"],
                 prm["mu"], prm["mu_roll"], dt, 1.0 if static else 0.0].astype(np.float64)


def forces_numpy(Pall, AXall, ignore, idx, par):
    """contact force, torque and sum of normal forces of the candidate points idx (CPU reference; the GPU
    kernel in gpu.py is a line-by-line copy).  `ignore` is updated in place."""
    Rg, tg, Rn, tn = par[0:9].reshape(3, 3), par[9:12], par[12:21].reshape(3, 3), par[21:24]
    c, Q, v, w = par[24:27], par[27:36].reshape(3, 3), par[36:39], par[39:42]
    Rm, Hm, kk, cd, kt, mu, mur, dt, static = par[42:51]
    P = Pall[idx]
    pw = P @ Rg.T + tg
    loc = (pw - c) @ Q
    r = np.hypot(loc[:, 0], loc[:, 1])
    inside = (r < Rm) & (np.abs(loc[:, 2]) < Hm / 2)
    d0 = None
    if ignore is not None:                      # ignore = how deep each point already was in the drawing
        ignore[idx[~inside]] = 0.0              # once it has come out it is an ordinary contact point
        d0 = ignore[idx][inside]
    if not inside.any():
        return np.zeros(3), np.zeros(3), 0.0
    pw, loc, r, Pi = pw[inside], loc[inside], r[inside], P[inside]
    dr, dtop, dbot = Rm - r, Hm / 2 - loc[:, 2], loc[:, 2] + Hm / 2
    depth = np.minimum(dr, np.minimum(dtop, dbot))
    nl = np.zeros_like(loc)
    rad = (dr <= dtop) & (dr <= dbot)
    nl[rad, 0] = loc[rad, 0] / np.maximum(r[rad], 1e-9)
    nl[rad, 1] = loc[rad, 1] / np.maximum(r[rad], 1e-9)
    nl[~rad & (dtop < dbot), 2] = 1.0
    nl[~rad & (dtop >= dbot), 2] = -1.0
    n = nl @ Q.T
    if d0 is not None:
        depth = np.maximum(depth - d0, 0.0)     # only penetration beyond the drawn overlap pushes back
    venv = np.zeros_like(pw) if static else (Pi @ Rn.T + tn - pw) / dt
    arm = pw - c
    vrel = v + np.cross(w, arm) - venv
    sep = -(vrel * n).sum(1)
    f = np.maximum(0.0, kk * depth - cd * sep)
    Fn = -f[:, None] * n
    vt = vrel + sep[:, None] * n
    axr = AXall[idx][inside]
    isr = np.abs(axr).sum(1) > 0
    va = (vt * axr).sum(1)[:, None] * axr
    vr = np.where(isr[:, None], vt - va, 0.0)
    va = np.where(isr[:, None], va, vt)
    Ft = np.zeros_like(vt)
    for vv, mu_ in ((va, mu), (vr, mur)):
        vn_ = np.linalg.norm(vv, axis=1)
        ft = np.minimum(mu_ * f, kt * vn_)
        Ft -= (ft / np.maximum(vn_, 1e-9))[:, None] * vv
    Fc = Fn + Ft
    return Fc.sum(0), np.cross(arm, Fc).sum(0), float(f.sum())


_DYN_OK = {}


def _dyn_ok(nat):
    """the Rust contact forces agree with forces_numpy on this machine (checked once, on random contacts)"""
    if id(nat) not in _DYN_OK:
        ok = False
        try:
            if hasattr(nat, "forces") and getattr(nat, "_fma", False):
                rng = np.random.default_rng(3)
                prm = dict(k=2e5, c=300.0, kt=50.0, mu=0.5, mu_roll=0.02)
                ok = True
                for i in range(60):
                    N = (1, 2, 40, 900)[i % 4]
                    P = rng.random((N, 3)) * 0.4 - 0.2
                    AX = np.zeros((N, 3))
                    AX[rng.random(N) < 0.3] = _rot(rng.standard_normal(3), 1.0)[0]
                    ig = None if i % 3 == 0 else np.maximum(rng.random(N) * 0.004 - 0.002, 0.0)
                    idx = rng.choice(N, int(rng.integers(0, N + 1)), replace=False).astype(np.int64)
                    R1, R2, R3 = (_rot(rng.standard_normal(3), rng.random() * 6) for _ in range(3))
                    tg = rng.random(3) * 0.01
                    par = pack_par(R1, tg, R2, tg + rng.random(3) * 1e-4, rng.random(3) * 0.02, R3,
                                   rng.standard_normal(3) * 0.1, rng.standard_normal(3), 0.06 + rng.random() * 0.1,
                                   0.1 + rng.random() * 0.2, prm, 0.002, i % 7 == 0)
                    i1 = None if ig is None else ig.copy()
                    i2 = None if ig is None else ig.copy()
                    a = forces_numpy(P, AX, i1, idx, par)
                    b = nat.forces(P, AX, i2, idx, par)
                    if not (all(np.array_equal(np.asarray(x), np.asarray(y)) for x, y in zip(a, b))
                            and (ig is None or np.array_equal(i1, i2))):
                        ok = False
                        break
        except Exception:
            ok = False
        _DYN_OK[id(nat)] = ok
    return _DYN_OK[id(nat)]


def forces_cpu(Pall, AXall, ignore, idx, par):
    """forces_numpy, from Rust when available (rust/ks_core/src/dynf.rs: the same numbers, to the last bit)"""
    try:
        import native
        nat = native.core
    except Exception:
        nat = None
    if nat is not None and _dyn_ok(nat) and Pall.dtype == np.float64 and AXall.dtype == np.float64 \
            and (ignore is None or (ignore.dtype == np.float64 and ignore.flags.writeable)) and len(Pall) == len(AXall) \
            and (ignore is None or len(ignore) == len(Pall)):
        Fc, tau, fs = nat.forces(Pall, AXall, ignore, np.ascontiguousarray(idx, np.int64),
                                 np.ascontiguousarray(par, np.float64))
        return np.array(Fc), np.array(tau), fs
    return forces_numpy(Pall, AXall, ignore, idx, par)


DYN_BACKEND = "auto"        # "auto": GPU when available; None: CPU; or an object like gpu.DynGpu (tests)


def kin_schedule(L, A, res, m, pair, prm):
    """mechanism poses on a time line: settle, (go to start), clamp close, lift up, lift down, clamp open"""
    import assess
    lift, cl = pair["lift"], pair["clamp"]
    p0 = {g: (np.eye(3), np.zeros(3)) for g in m["groups"]}
    null = mobility(m["joints"], m["groups"], m["ground"], p0, m["Lsc"], m.get("belts"))
    drivers = assess.choose_drivers(m, null, p0)
    Sl = assess.LockedSweeper(L, A, res, m, m["joints"][lift["di"]], locks=[m["joints"][k] for k in drivers if k != lift["di"]])
    Sc = None if cl is None else assess.LockedSweeper(
        L, A, res, m, m["joints"][cl["di"]], locks=[m["joints"][k] for k in drivers if k != cl["di"]])
    sched = [(0.0, dict(p0))]
    poses = dict(p0)
    t = prm["t_settle"]
    sched.append((t, dict(poses)))

    def drive(S, frm, to, dur, step):
        nonlocal poses, t
        if S is None or abs(to - frm) < 1e-9:
            return
        n = max(1, int(np.ceil(abs(to - frm) / step)))
        for _ in range(n):
            r = S.step(poses, (to - frm) / n)
            if r is None:
                break
            poses = r[0]
            t += dur / n
            sched.append((t, dict(poses)))
    # to the cycle start (as drawn -> lift down, clamp open), at working speed
    drive(Sl, 0.0, pair["lift_home"], prm["t_lift"] * abs(pair["lift_home"]) / max(abs(pair["lift_far"] - pair["lift_home"]), 1e-9), 2.5)
    drive(Sc, 0.0, pair["clamp_open"], prm["t_clamp"] * abs(pair["clamp_open"]) / max(abs(pair["clamp_closed"] - pair["clamp_open"]), 1e-9), 5.0)
    t += prm["t_settle"]
    sched.append((t, dict(poses)))
    t_cycle = t
    drive(Sc, pair["clamp_open"], pair["clamp_closed"], prm["t_clamp"], 5.0)
    drive(Sl, pair["lift_home"], pair["lift_far"], prm["t_lift"], 2.5)
    t += 0.3
    sched.append((t, dict(poses)))
    drive(Sl, pair["lift_far"], pair["lift_home"], prm["t_lift"], 2.5)
    drive(Sc, pair["clamp_closed"], pair["clamp_open"], prm["t_clamp"], 5.0)
    t += 0.5
    sched.append((t, dict(poses)))
    return sched, t_cycle


def run(L, A, res, m, pair, drum, log=print, prm=None, path=None, path_poses=None, rollers=None):
    prm = dict(PARAMS, **(prm or {}))
    N = A["N"]
    sched, t_cycle = kin_schedule(L, A, res, m, pair, prm)
    times = np.array([s[0] for s in sched])

    dt = prm["dt"]
    tgrid = np.arange(0.0, times[-1] + 2 * dt, dt)
    seg = np.clip(np.searchsorted(times, tgrid, side="right") - 1, 0, len(times) - 2)
    PR, PT = {}, {}
    for g in m["groups"]:
        Rs = np.empty((len(tgrid), 3, 3))
        Ts = np.empty((len(tgrid), 3))
        for k_, (i, tt_) in enumerate(zip(seg, tgrid)):
            u = 0.0 if times[i + 1] == times[i] else min(1.0, max(0.0, (tt_ - times[i]) / (times[i + 1] - times[i])))
            Rs[k_], Ts[k_] = _slerp_pose(sched[i][1][g], sched[i + 1][1][g], u)
        PR[g], PT[g] = Rs, Ts / 1000.0

    def pose_at(g, t):
        k_ = min(int(round(t / dt)), len(tgrid) - 1)
        return PR[g][k_], PT[g][k_]

    # workpiece body
    c0, Q0, Rr, H = fit_cylinder(L, drum)
    Rm, Hm = Rr / 1000.0, H / 1000.0
    mass = prm["mass"]
    Ib = np.diag([mass * (3 * Rm ** 2 + Hm ** 2) / 12] * 2 + [mass * Rm ** 2 / 2])
    Ib_inv = np.linalg.inv(Ib)
    c = c0 / 1000.0
    Q = Q0.copy()
    v = np.zeros(3)
    w = np.zeros(3)
    reach = np.sqrt(Rm ** 2 + (Hm / 2) ** 2) + 0.01

    def poses_of(g):
        """the different (workpiece pose, body pose) pairs along the path, for body g (None/"static": fixed)"""
        ident_ = (np.eye(3), np.zeros(3))
        seen, out_ = set(), []
        for (Rd, td), Pg in zip(path, path_poses):
            Rg_, tg_ = Pg.get(g, ident_) if g not in (None, "static") else ident_
            sig_ = (np.round(np.r_[np.ravel(Rd), td, np.ravel(Rg_), tg_], 2)).tobytes()
            if sig_ not in seen:
                seen.add(sig_)
                out_.append((np.asarray(Rd), np.asarray(td), np.asarray(Rg_), np.asarray(tg_)))
        return out_

    def near_grid(X, g, margin, cell=40.0):
        """coarse answer to "can X (points in the frame of body g, mm) come within `margin` of the workpiece
        anywhere on its path": a yes/no grid of 40 mm cells filled once per pose, then one look-up per
        point.  Never says no wrongly (cells are grown by their own half diagonal); the exact test follows.
        A station frame has millions of triangles; testing each against every pose was the slow part."""
        if not path or not len(X):
            return np.ones(len(X), bool)
        ps = poses_of(g)
        cs = np.array([Rg_.T @ (Rd @ c0 + td - tg_) for Rd, td, Rg_, tg_ in ps])
        rr = float(np.hypot(Rr, H / 2)) + margin + cell
        lo_ = cs.min(0) - rr
        dims = np.maximum(np.ceil((cs.max(0) + rr - lo_) / cell).astype(int), 1)
        if int(np.prod(dims)) > 4_000_000:
            return np.ones(len(X), bool)
        gi = np.stack(np.meshgrid(*[np.arange(n) for n in dims], indexing="ij"), -1).reshape(-1, 3)
        G_ = lo_ + (gi + 0.5) * cell
        occ = np.zeros(len(G_), bool)
        grow = margin + cell * 0.87
        for Rd, td, Rg_, tg_ in ps:
            todo = np.nonzero(~occ)[0]
            loc = (G_[todo] @ Rg_.T + tg_ - (Rd @ c0 + td)) @ (Rd @ Q0)
            occ[todo[(np.hypot(loc[:, 0], loc[:, 1]) < Rr + grow) & (np.abs(loc[:, 2]) < H / 2 + grow)]] = True
        ci = np.floor((X - lo_) / cell).astype(np.int64)
        ok = np.all((ci >= 0) & (ci < dims), axis=1)
        out_ = np.zeros(len(X), bool)
        c_ = ci[ok]
        out_[ok] = occ[(c_[:, 0] * dims[1] + c_[:, 1]) * dims[2] + c_[:, 2]]
        return out_

    def tri_near(T, g=None, margin=150.0):
        """triangles that can come near the workpiece somewhere along its path: checked before they are
        turned into contact points (the sampling of everything around the station was most of the set-up)"""
        if not path or not len(T):
            return np.ones(len(T), bool)
        # box around every place the workpiece centre takes (seen from this body): most triangles of a big
        # machine frame are far outside it and need no further arithmetic
        ident_ = (np.eye(3), np.zeros(3))
        cs = []
        for (Rd, td), Pg in zip(path, path_poses):
            Rg_, tg_ = Pg.get(g, ident_) if g is not None else ident_
            cs.append(np.asarray(Rg_).T @ (Rd @ c0 + td - np.asarray(tg_)))
        cs = np.array(cs)
        rr = float(np.hypot(Rr, H / 2)) + margin
        full = np.zeros(len(T), bool)
        pre = np.nonzero(np.all((T.max(1) >= cs.min(0) - rr) & (T.min(1) <= cs.max(0) + rr), axis=1))[0]
        # small triangles (nearly all of them): the grid decides.  Kept slightly generously; the sampled
        # points get the exact test below.  Large ones go through the exact per-pose test.
        cen = T[pre].mean(1)
        ext = np.linalg.norm(T[pre] - cen[:, None], axis=2).max(1)
        small = ext <= 40.0
        full[pre[small]] = near_grid(cen[small], g, margin + 40.0)
        pre = pre[~small]
        T = T[pre]
        cen, ext = cen[~small], ext[~small]
        keep = np.zeros(len(T), bool)
        seen = set()
        todo = np.arange(len(T))                 # only what no earlier pose has kept is tested again
        for (Rd, td), Pg in zip(path, path_poses):
            Rg_, tg_ = Pg.get(g, (np.eye(3), np.zeros(3))) if g is not None else (np.eye(3), np.zeros(3))
            sig_ = (np.round(np.r_[np.ravel(Rd), td, np.ravel(Rg_), tg_], 2)).tobytes()
            if sig_ in seen or not len(todo):
                continue
            seen.add(sig_)
            pw = cen[todo] @ np.asarray(Rg_).T + np.asarray(tg_)
            loc = (pw - (Rd @ c0 + td)) @ (Rd @ Q0)
            e_ = ext[todo]
            hit = (np.hypot(loc[:, 0], loc[:, 1]) < Rr + margin + e_) & (np.abs(loc[:, 2]) < H / 2 + margin + e_)
            keep[todo[hit]] = True
            todo = todo[~hit]
        full[pre[keep]] = True
        return full

    # colliders: mechanism bodies (posed) and the fixed surroundings near the station
    ginst = {g: [x for x in A["groups"][g] if x < N] for g in m["groups"]}
    cols = {}
    for g, xs in ginst.items():
        if xs and g != m["ground"]:
            Tg = np.vstack([L.world_tris(i) for i in xs])
            cols[g] = Collider(Tg[tri_near(Tg, g)])
    mine = {x for g, xs in ginst.items() if g != m["ground"] for x in xs} | {drum}
    allm = [x for xs in ginst.values() for x in xs]
    lo = np.minimum(L.lo[allm].min(0), L.lo[drum]) - 400
    hi = np.maximum(L.hi[allm].max(0), L.hi[drum]) + 400
    stat = [i for i in range(N) if i not in mine and np.all(L.lo[i] <= hi) and np.all(L.hi[i] >= lo)
            and np.all(np.abs(L.lo[i]) < 1e8)]
    ST = np.vstack([L.world_tris(i) for i in stat]) if stat else np.zeros((0, 3, 3))
    SL = np.concatenate([np.full(len(L.world_tris(i)), i) for i in stat]) if stat else np.zeros(0, np.int64)
    if len(ST):
        k = np.all((ST.min(1) <= hi) & (ST.max(1) >= lo), 1)
        ST, SL = ST[k], SL[k]
    if len(ST):
        k = tri_near(ST, margin=70.0)
        ST, SL = ST[k], SL[k]
    cols["static"] = Collider(ST, spacing=20.0, labels=SL, roll=rollers or {})
    # the same test once more on the sampled points themselves (the triangle test keeps whole triangles)
    if path:
        for g, col in cols.items():
            if not len(col.P):
                continue
            P_ = col.P * 1000.0
            keep = np.zeros(len(P_), bool)
            seen = set()
            mg = 60.0 if g == "static" else 150.0
            todo = np.nonzero(near_grid(P_, g, mg))[0]
            for (Rd, td), Pg in zip(path, path_poses):
                Rg_, tg_ = (np.eye(3), np.zeros(3)) if g == "static" else Pg.get(g, (np.eye(3), np.zeros(3)))
                sig_ = (np.round(np.r_[np.ravel(Rd), td, np.ravel(Rg_), tg_], 2)).tobytes()
                if sig_ in seen or not len(todo):
                    continue
                seen.add(sig_)
                loc = (P_[todo] @ np.asarray(Rg_).T + np.asarray(tg_) - (Rd @ c0 + td)) @ (Rd @ Q0)
                hit = (np.hypot(loc[:, 0], loc[:, 1]) < Rr + mg) & (np.abs(loc[:, 2]) < H / 2 + mg)
                keep[todo[hit]] = True
                todo = todo[~hit]
            col.subset(keep)
    log(f"   dynamics: drum R={Rr:.0f} H={H:.0f} mm, {mass:.0f} kg, mu={prm['mu']}; contact points "
        + ", ".join(f"{len(cc.P)}" for cc in cols.values()))

    T_end = times[-1]
    n_steps = int(T_end / dt)
    frame_every = max(1, int(round(1.0 / prm["fps"] / dt)))
    # overlaps already in the drawing (deeper than 2 mm) are a modelling tolerance, not a contact
    for g, col in cols.items():
        if col.tree is None:
            continue
        Rg, tg = pose_at(g, 0.0) if g != "static" else (np.eye(3), np.zeros(3))
        pw = col.P @ Rg.T + tg
        loc = (pw - c) @ Q
        r = np.hypot(loc[:, 0], loc[:, 1])
        depth = np.minimum(Rm - r, np.minimum(Hm / 2 - loc[:, 2], loc[:, 2] + Hm / 2))
        # Overlaps already in the drawing are a modelling tolerance.  They used to be switched off until the
        # point left the workpiece, which also switched off the rollers it stands on (drawn a hair inside),
        # so it sank through the conveyor.  Now the drawn depth is kept as a rest offset: no push at the
        # start, full resistance against going any deeper.
        col.ignore = np.maximum(depth, 0.0)
    gd = DYN_BACKEND
    if gd == "auto":
        try:
            import gpu
            gd = gpu.dyn_backend()
        except Exception:
            gd = None
    if gd is not None:
        try:
            for g, col in cols.items():
                if col.tree is not None:
                    gd.add(g, col.P, col.ax, col.ignore)
            log("   contact forces on the GPU")
        except Exception as e:
            log(f"   GPU dynamics unavailable ({type(e).__name__}), using the CPU")
            gd = None
    frames, stats = [], dict(peak_force=0.0, max_tilt=0.0, max_slip=0.0, fall_speed=0.0)
    carrier_ref, ref0 = None, None
    cand, cand_at = {}, {}
    poses_prev = {g: pose_at(g, 0.0) for g in cols if g != "static"}
    ident = (np.eye(3), np.zeros(3))
    for step in range(n_steps + 1):
        t = step * dt
        poses_now = {g: pose_at(g, t) for g in cols if g != "static"}
        poses_next = {g: pose_at(g, t + dt) for g in cols if g != "static"}
        poses_now_all = poses_now
        F = mass * G
        tau = np.zeros(3)
        ftot, touch = 0.0, {}
        for g, col in cols.items():
            if col.tree is None:
                continue
            Rg, tg = poses_now.get(g, ident)
            # candidate points: a 30 mm shell around the workpiece surface.  The search over all surface
            # points was most of the time per step; it is repeated only once the workpiece has moved 6 mm
            # relative to this body since the last search (nothing changes while everything stands still)
            q = Rg.T @ (c - tg)
            Qr = Rg.T @ Q
            last = cand_at.get(g)
            if last is None or np.linalg.norm(q - last[0]) + reach * np.linalg.norm(Qr - last[1]) > 0.006:
                cand_at[g] = (q, Qr)
                idx = np.asarray(col.tree.query_ball_point(q, reach + 0.03), dtype=np.int64)
                if len(idx):
                    loc0 = (col.P[idx] @ Rg.T + tg - c) @ Q
                    r0 = np.hypot(loc0[:, 0], loc0[:, 1])
                    near = (r0 < Rm + 0.03) & (np.abs(loc0[:, 2]) < Hm / 2 + 0.03) & \
                           ((r0 > Rm - 0.03) | (np.abs(loc0[:, 2]) > Hm / 2 - 0.03))
                    idx = idx[near]
                cand[g] = idx
                if gd is not None:
                    gd.candidates(g, idx)
            idx = cand[g]
            if not len(idx):
                continue
            Rn, tn = poses_next.get(g, ident)
            par = pack_par(Rg, tg, Rn, tn, c, Q, v, w, Rm, Hm, prm, dt, g == "static")
            if gd is not None:
                Fc_, tau_, fs_ = gd.forces(g, par)
            else:
                Fc_, tau_, fs_ = forces_cpu(col.P, col.ax, col.ignore, idx, par)
            if fs_ == 0.0 and not np.any(Fc_):
                continue
            F = F + Fc_
            tau = tau + tau_
            ftot += fs_
            touch[g] = touch.get(g, 0.0) + fs_
        # integrate
        v = v + F / mass * dt
        c = c + v * dt
        Iw = Q @ Ib @ Q.T
        w = w + np.linalg.solve(Iw, tau - np.cross(w, Iw @ w)) * dt
        Q = _rot(w, np.linalg.norm(w) * dt) @ Q
        if step % 200 == 0:
            u_, _, vt_ = np.linalg.svd(Q)
            Q = u_ @ vt_
        stats["peak_force"] = max(stats["peak_force"], ftot)
        for g_, f_ in touch.items():
            key_ = "peak_" + (str(g_) if g_ != "static" else "fixed")
            if f_ > stats.get(key_, 0.0):
                stats[key_] = f_
                stats["t_" + key_] = t - t_cycle
        if t >= t_cycle:
            if ref0 is None:                 # tilt / offset are reported against the start of the cycle (the
                ref0 = (Q.copy(), c * 1000)   # drawing may show the station mid-stroke)
            tilt = np.degrees(np.arccos(np.clip((Q @ np.array([0, 0, 1.0])) @ (ref0[0] @ np.array([0, 0, 1.0])), -1, 1)))
            stats["max_tilt"] = max(stats["max_tilt"], tilt)
            stats["fall_speed"] = max(stats["fall_speed"], -v[1])
            # slip relative to the moving body that carries most of the weight
            mv = {g: f_ for g, f_ in touch.items() if g != "static"}
            if mv and max(mv.values()) > 0.5 * mass * 9.81:
                g = max(mv, key=mv.get)
                Rg, tg = poses_now[g]
                rel = Rg.T @ (c - tg)
                if carrier_ref is None or carrier_ref[0] != g:
                    carrier_ref = (g, rel)
                stats["max_slip"] = max(stats["max_slip"], float(np.linalg.norm(rel - carrier_ref[1])) * 1000)
            else:
                carrier_ref = None
            if step % frame_every == 0:
                Rd = Q @ Q0.T
                td = c * 1000 - Rd @ c0
                frames.append(({int(g): (pose_at(g, t)[0].tolist(), (pose_at(g, t)[1] * 1000).tolist()) for g in m["groups"]},
                               (Rd.tolist(), td.tolist())))
        if not np.all(np.isfinite(c)) or np.linalg.norm(c * 1000 - c0) > 5000:
            log("   dynamics diverged / workpiece lost")
            break
    Qr, cr = ref0 if ref0 is not None else (Q0, c0)
    stats["final_offset_mm"] = float(np.linalg.norm(c * 1000 - cr))
    stats["final_tilt"] = float(np.degrees(np.arccos(np.clip((Q @ [0, 0, 1.0]) @ (Qr @ [0, 0, 1.0]), -1, 1))))
    return frames, stats, 1.0 / prm["fps"]


def roller_axes(recs, A):
    """instances of freely turning rollers (assessed revolutes, free over 360 deg) -> unit axis"""
    out = {}
    N = A["N"]
    for r in recs:
        if r.get("kind") == "R" or "revolute" in str(r.get("driver", "")):
            if r.get("status") == "free" and r.get("axis") is not None:
                a = np.asarray(r["axis"], float)
                a = a / np.linalg.norm(a)
                for g in r.get("moving", []):
                    for x in r["groups"].get(g, r["groups"].get(str(g), [])):
                        if x < N:
                            out[int(x)] = a
    return out


def _load(wd):
    import analyze_layout as al
    from assess import apply_relocations
    L, res = al.load(wd)
    A, mechs, ghosts = pickle.load(open(os.path.join(wd, "assess_prep.pkl"), "rb"))
    for g in ghosts:
        L.lo[g] = np.full(3, 1e9)
        L.hi[g] = np.full(3, 1e9 + 1)
    apply_relocations(L, res, A)
    recs = pickle.load(open(os.path.join(wd, "assessment.pkl"), "rb"))
    return L, res, A, mechs, recs


def stations(recs, mechs, A):
    """lift + clamp pairs, and single actuators that carry a workpiece on their own (a tipper)"""
    import cycle
    out = cycle.find_pairs(recs, mechs, A)
    used = {id(p["lift"]) for p in out} | {id(p["clamp"]) for p in out}
    taken = {(p["mech"]) for p in out}
    for r in recs:
        if id(r) in used or r.get("di") is None or r.get("status") in ("locked", "error") or r.get("mech") in taken:
            continue
        pay = [d for d in (r.get("payload") or {}).values() if d.get("release") or d.get("pickup") or {"follow", "push"} & set(d.get("mode", []))]
        if not pay or r.get("kind") == "R" and r.get("status") == "free":
            continue
        far = r["plus"] if abs(r["plus"]) >= abs(r["minus"]) else r["minus"]
        if abs(far) < 1e-6:
            continue
        out.append(dict(mech=r["mech"], lift=r, clamp=None, lift_home=0.0, lift_far=float(far),
                        clamp_open=0.0, clamp_closed=0.0))
        taken.add(r["mech"])
    return out


def _one(ctx, k, prm, log):
    """dynamic work cycle of the k-th lift/clamp station"""
    import cycle
    L, res, A, mechs, recs = ctx
    pair = stations(recs, mechs, A)[k]
    m = mechs[pair["mech"]]
    drum = sorted({b for d in (pair["lift"].get("payload") or {}).values() for bs in d["groups"].values() for b in bs})
    if not drum:
        return None
    log(f"dynamic work cycle: mechanism {pair['mech']}")
    # where the workpiece can be: where it starts, or riding on one of the moving bodies at any moment of
    # the cycle (plus a margin for sliding and settling).  This replaces the slow quasi-static pre-run
    # that was only used to find that region.
    sched, _ = kin_schedule(L, A, res, m, pair, dict(PARAMS, **(prm or {})))
    path, path_poses = [(np.eye(3), np.zeros(3))], [{}]
    for _, poses in sched[::max(1, len(sched) // 16)]:
        pp = {int(g): (np.asarray(v[0]), np.asarray(v[1])) for g, v in poses.items()}
        for g, (Rg_, tg_) in pp.items():
            if g != m["ground"]:
                path.append((Rg_, tg_))
                path_poses.append(pp)
        path.append((np.eye(3), np.zeros(3)))
        path_poses.append(pp)
    frames, stats, fdt = run(L, A, res, m, pair, drum[0], log, prm, path=path, path_poses=path_poses,
                             rollers=roller_axes(recs, A))
    log("   " + ", ".join(f"{k_}={v:.1f}" for k_, v in stats.items()))
    N = A["N"]
    return dict(mech=pair["mech"], groups={int(g): [x for x in A["groups"][g] if x < N] for g in m["groups"]},
                drum=[int(drum[0])], frames=frames, dt=fdt, stats=stats, dynamic=True)


def _job(args):
    wd, k, prm = args[:3]
    try:
        import native
        native.share_among(args[3] if len(args) > 3 else 1)
    except Exception:
        pass
    lines = []
    out = _one(_load(wd), k, prm, lambda *a: lines.append(" ".join(str(x) for x in a)))
    return k, out, lines


def station_key(ctx, pair, prm):
    """what a station's work cycle depends on (see fingerprint.py)"""
    import fingerprint as fpm
    L, res, A, mechs, recs = ctx
    N = A["N"]
    m = mechs[pair["mech"]]
    drum = sorted({b for d in (pair["lift"].get("payload") or {}).values() for bs in d["groups"].values() for b in bs})
    ids = sorted({x for g in m["groups"] for x in A["groups"][g] if x < N} | set(drum))
    if not ids:
        return None
    lo, hi = L.lo[ids].min(0) - 1500, L.hi[ids].max(0) + 1500
    near = sorted(int(i) for i in np.nonzero(np.all((L.lo <= hi) & (L.hi >= lo), axis=1))[0])
    return fpm.digest(dict(lift=pair["lift"].get("_key"), clamp=(pair["clamp"] or {}).get("_key"),
                           nums=[pair["lift_home"], pair["lift_far"], pair["clamp_open"], pair["clamp_closed"]],
                           groups=sorted(sorted(int(x) for x in A["groups"][g]) for g in m["groups"]),
                           prm=dict(PARAMS, **(prm or {})), drum=drum,
                           parts=[(i, fpm.named(L, i)) for i in near], ver="dyn1"))


def build(wd, log=print, prm=None):
    import cycle
    import fingerprint as fpm
    ctx = _load(wd)
    st_ = stations(ctx[4], ctx[3], ctx[2])
    n = len(st_)
    keys = []
    for p_ in st_:
        try:
            keys.append(station_key(ctx, p_, prm))
        except Exception:
            keys.append(None)
    prev = {}
    for c in (fpm.prev_file(wd, "cycles.pkl", keep=False) or []):
        if c and c.get("_key"):
            prev[c["_key"]] = c
    def remap(c, k):                     # group ids of this run (named by their lowest part number)
        A_, m_ = ctx[2], ctx[3][st_[k]["mech"]]
        N_ = A_["N"]
        now = {int(g): [int(x) for x in A_["groups"][g] if x < N_] for g in m_["groups"]}
        by_min = {min(v): g for g, v in now.items() if v}
        gm = {int(g): by_min.get(min(v), int(g)) for g, v in c["groups"].items() if v}
        return dict(c, mech=st_[k]["mech"], groups={gm[g]: v for g, v in c["groups"].items()},
                    frames=[({gm.get(int(g), int(g)): P for g, P in fr[0].items()}, fr[1]) for fr in c["frames"]])
    kept = {k: remap(prev[keys[k]], k) for k in range(n) if keys[k] and keys[k] in prev}
    if kept:
        log(f"dynamic work cycles: {len(kept)} of {n} stations unchanged since the earlier run, reused")
    todo = [k for k in range(n) if k not in kept]
    out = []
    nw = 1
    if n > 1:
        try:
            from assess import n_workers
            nw = min(n, n_workers(per_gb=3.5))      # a station worker reaches ~3.3 GB on a large line
        except Exception:
            nw = 1
    nw = min(nw, max(1, len(todo)))
    got = dict(kept)
    if nw > 1:                                    # one station per core
        import parallel
        parallel._env()
        log(f"dynamic work cycles: {len(todo)} stations on {nw} cores")
        del ctx
        for k, o, lines in parallel.pool_map(nw, _job, [(wd, k, prm, nw) for k in todo],
                                             on_fail=lambda a, e: (a[1], None, [f"station {a[1]}: skipped ({e!r})"]), log=log):
            got[k] = o
            for ln in lines:
                log(ln)
    else:
        for k in todo:
            got[k] = _one(ctx, k, prm, log)
    for k in got:
        if got[k] and keys[k]:
            got[k]["_key"] = keys[k]
    out = [got[k] for k in sorted(got) if got[k]]
    pickle.dump(out, open(os.path.join(wd, "cycles.pkl"), "wb"))
    return out


if __name__ == "__main__":
    build(sys.argv[1])

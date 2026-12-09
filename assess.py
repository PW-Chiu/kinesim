import os
#!/usr/bin/env python3
"""Motion assessment of EVERY movable DOF: sweep its range and check interference.

  python3 assess.py <workdir>          (workdir prepared by run_step.py stages 1-3)

For each mechanism: independent drivers (actuators first), range per driver
(R: 360 deg; cylinder: stroke from its model code, e.g. SC80X60 -> 60 mm each way;
keyframe mechanisms: the travel between the two CAD poses; other prismatic: 300 mm),
sweep both directions with exact interference, classify the result.
Identical set-ups (same parts, same neighbourhood) are swept once and reused.
"""
import collections
import json
import pickle
import re
import sys
import time
import numpy as np
import analyze_layout as al
from mechanism import mobility, collide_grid
from simulate import Sweeper, joint_rate, rate_row, penetrating
from keyframes import find_copies, bodies_from_pairs, joints_between

STROKE = re.compile(r"(?:SC|TCL|TC-L|MGP|MGQ|CXS|TN|TDA|SDA|CQ2|CDQ2|MAL|CJ2|STM)[A-Z]*-?(\d+)[xX](\d+)")
WORKPIECE = re.compile(r"桶(?!轮)|barrel|drum|工件")


# ------------------------------------------------------------------ drivers
def choose_drivers(m, null, poses):
    idx = {g: k for k, g in enumerate(m["groups"])}
    def prio(j):
        lab = j["label"]
        if "cylinder" in lab or "致動器" in lab:
            return 0
        if lab.startswith("軸承"):
            return 1
        if j["kind"] == "H":
            return 1.5                     # a lead screw nut: swept in mm of travel
        if j["kind"] == "R":
            return 2
        if belted and j["kind"] == "P":
            return 1.9                     # a belt-driven axis: swept along its slide, the motor turns with it
        return 3
    belted = bool(m.get("belts"))
    # a body that only spins on one axis between two others (a bearing drawn as one solid between a pulley
    # and its shaft): its own spin is a motion of nothing; driving through it would sweep the pulley's
    # motion a second time (a whole CoreXY gantry, minutes each)
    byg = collections.defaultdict(list)
    for j in m["joints"]:
        byg[j["g1"]].append(j)
        byg[j["g2"]].append(j)
    idle = set()
    for g, js in byg.items():
        if g == m["ground"] or len(js) < 2 or any(j["kind"] != "R" for j in js):
            continue
        d0, p0_ = np.asarray(js[0]["d"], float), np.asarray(js[0]["p"], float)
        d0 = d0 / np.linalg.norm(d0)
        if all(abs(np.asarray(j["d"], float) @ d0) / np.linalg.norm(j["d"]) > 0.9999 and
               np.linalg.norm(np.cross(np.asarray(j["p"], float) - p0_, d0)) < 0.5 for j in js):
            idle.add(g)
    pr0 = prio

    def prio(j):
        return 5 if (j["g1"] in idle or j["g2"] in idle) else pr0(j)
    order = sorted(range(len(m["joints"])), key=lambda i: prio(m["joints"][i]))
    rows, chosen = [], []
    for i in order:
        g = np.asarray(null) @ rate_row(m["joints"][i], idx, poses, len(idx))
        if np.linalg.norm(g) < 1e-9:
            continue
        test = np.vstack(rows + [g])
        if np.linalg.matrix_rank(test, tol=1e-6) > len(rows):
            rows.append(g)
            chosen.append(i)
        if len(chosen) == len(null):
            break
    return chosen


class LockedSweeper(Sweeper):
    """driver rate = 1, the other independent drivers locked (rate = 0)"""
    def __init__(self, *a, locks=(), **k):
        super().__init__(*a, **k)
        self.locks = list(locks)

    def gang_rate(self, lj):
        """Several lead screws lifting one bed (a printer's Z with 3 screws, twin Y screws) are run together
        by their motors: driving one screw while the others stand still would only tilt the bed against its
        guides.  Parallel screw pairs run at the same lifting speed as the driven one; other drivers stay locked."""
        j = self.j
        if j["kind"] != "H" or lj["kind"] != "H":
            return 0.0
        c = float(np.asarray(j["d"]) @ np.asarray(lj["d"]))
        if abs(c) < 0.995:
            return 0.0
        from analyze_layout import LEAD

        def screw_side(jj):                    # +1: the screw is g2 (the nut body moves relative to it)
            nm = " ".join(str(self.L.names[x]) for x in self.A["groups"].get(jj["g2"], []) if x < self.N)
            return 1.0 if LEAD.search(nm) else -1.0
        return float(np.sign(c)) * screw_side(j) * screw_side(lj)

    def solve_twist(self, poses):
        # one body turning / sliding on a joint to a body that stands still: its twist never changes, so
        # the first solution is reused (a conveyor with 40 rollers was solved as a 40-joint system at every
        # step of every roller)
        const = getattr(self, "_const", None)
        if const is not None:
            return const
        null = self.rest_null(poses)
        if null is None:
            null = mobility(self.js, self.groups, self.ground, poses, self.Lsc, self.m.get("belts"))
        if len(null) == 0:
            return None
        n = len(self.groups)
        RR = np.array([rate_row(jj, self.idx, poses, n) for jj in [self.j] + self.locks])
        Gm = RR @ np.asarray(null).T
        gk = tuple(id(lj) for lj in self.locks)
        if getattr(self, "_gang_k", None) != gk:
            self._gang_k, self._gang = gk, [self.gang_rate(lj) for lj in self.locks]
        gr = self._gang
        rhs = [1.0] + list(gr)
        if np.abs(Gm[0]).max() < 1e-12:
            return None
        c = np.linalg.lstsq(Gm, np.array(rhs), rcond=None)[0]
        return c @ null


def drive_stroke(L, A, drv, N):
    """the stroke of a cylinder joint: from the model number of the rod / barrel whose contact makes the joint
    first, then from any part of the two bodies (a fixed frame carries other cylinders too, so its first
    model number may be another cylinder's)"""
    own = [L.names[x] for k in drv.get("keys", ()) for x in k[:2] if x < N]
    return stroke_of(own) or stroke_of([L.names[x] for g in (drv["g1"], drv["g2"]) for x in A["groups"][g] if x < N])


def stroke_of(names):
    import cylinders
    st = cylinders.stroke_of(names)
    if st:
        return st
    for n in names:
        mm = STROKE.search(n)
        if mm and 0 < float(mm.group(2)) <= 3000:            # "50x100100" (suffix glued on) is not a stroke
            return float(mm.group(2))
    return None


# ------------------------------------------------------------------ fast geometry for revolutes
def axisym_instance(L, i, p, d):
    _, _, r, M = L.inst[i]
    R, t = M[:3, :3], M[:3, 3]
    for f in L.mesh[r][2]:
        if f["kind"] == "plane":
            if abs(abs((R @ f["ez"]) @ d) - 1) > 1e-3:
                return False
        elif f["kind"] in ("cylinder", "cone", "torus"):
            if abs(abs((R @ f["ez"]) @ d) - 1) > 1e-3 or np.linalg.norm(np.cross(R @ f["o"] + t - p, d)) > 0.5:
                return False
        else:
            return envelope_axisym(L, i, p, d)
    return True


_ENV_CACHE = {}


def envelope_axisym(L, i, p, d, slice_mm=1.0, sectors=24, tol=0.4):
    """numeric test for parts with free-form faces (bearing balls and seals, rounded hubs): rotating the
    part about the axis cannot touch anything new if, on every axial slice, its outer and inner radius are
    the same at all angles (whatever is non-round sits inside that envelope, like the balls of a bearing).
    Checked on points sampled densely over the surface; a sparse or uneven sample only makes it say no."""
    _, _, r, M = L.inst[i]
    R, t = M[:3, :3], M[:3, 3]
    dl, pl = R.T @ d, R.T @ (p - t)                       # axis in the part's own frame -> cache per design
    key = (r, tuple(np.round(dl * 1e4).astype(int)), tuple(np.round(np.cross(pl, dl) * 10).astype(int)))
    if key in _ENV_CACHE:
        return _ENV_CACHE[key]
    V, F = L.mesh[r][0], L.mesh[r][1]
    T = V[F]
    area = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2
    n = int(min(600_000, max(20_000, area.sum() * 3.0)))
    rng = np.random.default_rng(0)
    k = rng.choice(len(T), n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    P = T[k, 0] + u[:, None] * (T[k, 1] - T[k, 0]) + v[:, None] * (T[k, 2] - T[k, 0])
    P = np.vstack([P, V])
    q = P - pl
    ax = q @ dl
    radial = q - np.outer(ax, dl)
    rad = np.linalg.norm(radial, axis=1)
    e1 = np.cross(dl, [1.0, 0, 0] if abs(dl[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(dl, e1)
    th = np.arctan2(radial @ e2, radial @ e1)
    sl = np.floor((ax - ax.min()) / slice_mm).astype(int)
    sc = np.minimum(((th + np.pi) / (2 * np.pi) * sectors).astype(int), sectors - 1)
    ns = sl.max() + 1
    cell = sl * sectors + sc
    rmax = np.full(ns * sectors, -np.inf)
    rmin = np.full(ns * sectors, np.inf)
    np.maximum.at(rmax, cell, rad)
    np.minimum.at(rmin, cell, rad)
    rmax, rmin = rmax.reshape(ns, sectors), rmin.reshape(ns, sectors)
    ok = True
    for s0 in range(ns):                                  # each slice with its two neighbours merged in
        a, b = max(0, s0 - 1), min(ns, s0 + 2)
        hi_ = rmax[a:b].max(0)
        lo_ = rmin[a:b].min(0)
        fin = np.isfinite(hi_)
        if not fin.any():
            continue
        if not fin.all() or hi_.max() - hi_.min() > tol or lo_.max() - lo_.min() > tol:
            ok = False
            break
    _ENV_CACHE[key] = ok
    return ok


def trim_static_to_swept(S, p, d, margin=8.0):
    """keep only static triangles inside the cylinder swept by the moving triangles around (p, d)"""
    allT = np.vstack([v[0] for v in S.geo.values()]) if S.geo else np.zeros((0, 3, 3))
    if len(allT) == 0:
        return
    q = allT.reshape(-1, 3) - p
    ax = q @ d
    rad = np.linalg.norm(q - np.outer(ax, d), axis=1)
    rmax, a0, a1 = rad.max() + margin, ax.min() - margin, ax.max() + margin
    # instance-level cull first (bbox vs swept cylinder), then triangle-level
    keep_i = []
    for i in S.static_inst:
        c = (S.L.lo[i] + S.L.hi[i]) / 2 - p
        h = np.linalg.norm(S.L.hi[i] - S.L.lo[i]) / 2
        ca_ = c @ d
        if np.linalg.norm(c - ca_ * d) - h <= rmax and ca_ + h >= a0 and ca_ - h <= a1:
            keep_i.append(i)
    S.static_inst = keep_i
    S.sgeo = S._pack_static(keep_i)
    T, I, F = S.sgeo
    if len(T) == 0:
        return
    c = T.mean(1) - p
    ca = c @ d
    cr = np.linalg.norm(c - np.outer(ca, d), axis=1)
    ext = np.linalg.norm(T - T.mean(1, keepdims=True), axis=2).max(1)
    keep = (cr - ext <= rmax) & (ca + ext >= a0) & (ca - ext <= a1)
    # radial profile of the swept solid: for every axial slice, the largest radius any moving triangle
    # reaches there (a triangle's farthest point from the axis is one of its corners, so this is exact).
    # A static triangle that stays outside that radius over its whole axial extent can never be touched.
    k = np.flatnonzero(keep)
    if len(k):
        w = 4.0
        qa = ax.reshape(-1, 3)
        qr = rad.reshape(-1, 3)
        nb = int(np.ceil((a1 - a0) / w)) + 1
        lo_b = np.clip(((qa.min(1) - a0) // w).astype(int), 0, nb - 1)
        hi_b = np.clip(((qa.max(1) - a0) // w).astype(int), 0, nb - 1)
        prof = np.full(nb + 1, -np.inf)
        rm = qr.max(1)
        span = hi_b - lo_b
        for s_ in range(int(span.max()) + 1):          # spread each triangle over the slices it covers
            sel = span >= s_
            np.maximum.at(prof, lo_b[sel] + s_, rm[sel])
        prof = prof[:nb]
        pm = np.maximum(prof, np.maximum(np.r_[-np.inf, prof[:-1]], np.r_[prof[1:], -np.inf]))  # +-1 slice
        sb0 = np.clip(((ca[k] - ext[k] - a0) // w).astype(int), 0, nb - 1)
        sb1 = np.clip(((ca[k] + ext[k] - a0) // w).astype(int), 0, nb - 1)
        # range max of pm over [sb0, sb1] with a sparse table
        tab = [pm]
        while (1 << len(tab)) <= nb:
            prev, h = tab[-1], 1 << (len(tab) - 1)
            tab.append(np.maximum(prev, np.r_[prev[h:], np.full(h, -np.inf)]))
        ln = np.floor(np.log2(np.maximum(sb1 - sb0 + 1, 1))).astype(int)
        tabs = np.stack(tab)
        rq = np.maximum(tabs[ln, sb0], tabs[ln, sb1 - (1 << ln) + 1])
        pm_ = 2.0                                       # contact tolerance is 0.3 mm
        keep[k] = cr[k] - ext[k] <= rq + pm_
        S._env = (k[cr[k] - ext[k] <= rq + pm_], float(pm_))     # static triangles that reach the swept solid
        # and the other way round: a moving triangle whose swept ring never reaches any remaining static
        # triangle in its axial slices cannot hit anything (e.g. the flats of a shaft deep inside a hub)
        kk = np.flatnonzero(keep)
        g = next(iter(S.geo))
        if len(S.geo) == 1 and len(kk) and len(qa):
            s_lo = np.full(nb, np.inf)
            s_hi = np.full(nb, -np.inf)
            b0 = np.clip(((ca[kk] - ext[kk] - a0) // w).astype(int), 0, nb - 1)
            b1 = np.clip(((ca[kk] + ext[kk] - a0) // w).astype(int), 0, nb - 1)
            rl, rh = cr[kk] - ext[kk], cr[kk] + ext[kk]
            sp = b1 - b0
            for s_ in range(int(sp.max()) + 1):
                sel = sp >= s_
                np.minimum.at(s_lo, b0[sel] + s_, rl[sel])
                np.maximum.at(s_hi, b0[sel] + s_, rh[sel])
            mc = allT.mean(1) - p
            mca = mc @ d
            mcr = np.linalg.norm(mc - np.outer(mca, d), axis=1)
            mext = np.linalg.norm(allT - allT.mean(1, keepdims=True), axis=2).max(1)
            m_lo = mcr - mext
            # widen by one slice each side, then test each moving triangle on every slice it covers
            s_lo = np.minimum(s_lo, np.minimum(np.r_[np.inf, s_lo[:-1]], np.r_[s_lo[1:], np.inf]))
            s_hi = np.maximum(s_hi, np.maximum(np.r_[-np.inf, s_hi[:-1]], np.r_[s_hi[1:], -np.inf]))
            ok = np.zeros(len(allT), bool)
            sp2 = hi_b - lo_b
            for s_ in range(int(sp2.max()) + 1):
                sel = sp2 >= s_
                bb = np.minimum(lo_b + s_, nb - 1)
                ok |= sel & (rm + pm_ >= s_lo[bb]) & (m_lo - pm_ <= s_hi[bb])
            T0, I0, F0 = S.geo[g]
            if len(T0) == len(allT):
                S.geo[g] = (T0[ok], I0[ok], F0[ok])
    S._env_tris = T[keep] if getattr(S, "_env", None) is not None else None
    S.sgeo = (T[keep], I[keep], F[keep])


# ------------------------------------------------------------------ signature
def signature(L, S, drv):
    p, d = np.asarray(drv["p"], float), np.asarray(drv["d"], float)
    d = d / np.linalg.norm(d)
    mov = sorted(x for v in S.mov_inst.values() for x in v)
    c = np.mean([(L.lo[x] + L.hi[x]) / 2 for x in mov], 0)
    v = c - p - ((c - p) @ d) * d
    x = v / np.linalg.norm(v) if np.linalg.norm(v) > 1e-6 else np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 1.0, 0])
    x /= np.linalg.norm(x)
    y = np.cross(d, x)
    Rf = np.stack([x, y, d])
    def key(i):
        cc = Rf @ ((L.lo[i] + L.hi[i]) / 2 - p)
        return (L.inst[i][2], tuple(np.round(cc / 2.0).astype(int)))
    env = getattr(S, "_env_tris", None)
    if drv["kind"] == "R" and env is not None:
        # identical rollers along a conveyor: what matters is the geometry that can reach the swept solid,
        # seen from the axis.  Long frame rails pass far outside it, so they no longer make every roller
        # look different.  Frame: axis, and "up" as the reference direction around it.
        up = np.array([0.0, 1.0, 0.0])
        u = up - (up @ d) * d
        if np.linalg.norm(u) > 0.3:
            x = u / np.linalg.norm(u)
            y = np.cross(d, x)
            Rf = np.stack([x, y, d])
        cen = (env.mean(1) - p) @ Rf.T
        q = np.unique(np.round(cen * 2.0).astype(np.int64), axis=0)
        import hashlib
        hs = hashlib.sha1(q.tobytes()).hexdigest() + f":{len(q)}"
        if os.environ.get("KINESIM_DBGSIG"):
            print("SIG", len(env), len(q), hs[:10], sorted(key(i) for i in mov)[:3], np.round(d, 3), file=sys.stderr, flush=True)
        return (drv["kind"], "env", tuple(sorted(key(i) for i in mov)), hs)
    stat = sorted(set(S.sgeo[1].tolist())) if len(S.sgeo[1]) else []
    return (drv["kind"], tuple(sorted(key(i) for i in mov)), tuple(sorted(key(i) for i in stat)))


def _avail_mem_gb():
    try:
        if os.name == "nt":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("l", ctypes.c_ulong), ("m", ctypes.c_ulong), ("t", ctypes.c_ulonglong), ("a", ctypes.c_ulonglong),
                            ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong),
                            ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]
            s = MS()
            s.l = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
            return s.a / 2 ** 30
        for ln in open("/proc/meminfo"):
            if ln.startswith("MemAvailable"):
                return int(ln.split()[1]) / 2 ** 20
    except Exception:
        pass
    return 4.0


def n_workers(per_gb=0.9):
    """cores to use: leave one for the window; about 1.2 GB of memory per worker, but at least 2 on a
    machine with 4+ cores (Windows pages out idle memory rather than failing)"""
    env = os.environ.get("KINESIM_WORKERS")
    if env:
        return max(1, int(env))
    cpu = os.cpu_count() or 1
    usable = cpu - 1 if cpu > 2 else cpu
    by_mem = int((_avail_mem_gb() - 0.5) / per_gb)
    return max(1, min(usable, max(by_mem, 2 if cpu >= 4 else 1)))


# belts are hidden too: drawn in one position they cannot follow the carriage they pull (the belt drive
# itself is a motion constraint, belts.py)
BELT = re.compile(r"belt|皮帶|皮带|同步带|同步帶", re.I)


# assembly aids left in the model (alignment spacers, jigs): taken out before the machine runs
TOOLING = re.compile(r"align(ment)?[ _-]*(spacer|tool|jig)|\bjig\b|_jig|治具|assembly[ _-]*tool|組裝工具|组装工具", re.I)


def hide_flex(L):
    """belts, cables, hoses, drag-chain links: they bend and follow the machine, so they are not obstacles
    for a sweep (a drag chain drawn in one position would otherwise block the axis it follows)"""
    from analyze_layout import FLEX
    n = 0
    for i, nm in enumerate(L.names):
        if FLEX.search(str(nm)) or TOOLING.search(str(nm)):
            L.lo[i] = np.full(3, 1e9)
            L.hi[i] = np.full(3, 1e9 + 1)
            n += 1
    return n


def transfer_designs(L, A, mechs, ghosts, log=print):
    """Design reuse: a mechanism recognised at one station is mapped body by body onto other copies of
    the same design (which may be drawn in another pose, e.g. with the cylinder retracted and the fork
    resting on the conveyor, where contact rules would otherwise glue it). Accepted only if every joint
    closes in the copy's drawn pose."""
    from mechanism import joint_residual
    N = A["N"]
    byrep = collections.defaultdict(list)
    for i in range(N):
        if i not in ghosts:
            byrep[L.inst[i][2]].append(i)
    ctr = lambda i: (L.lo[i] + L.hi[i]) / 2
    taken = set()
    out = list(mechs)
    nid = 980000
    for m in mechs:
        if m.get("source") != "geometry" or len(m["groups"]) < 3:
            continue
        if not any(j["kind"] == "P" and "cylinder" in j.get("label", "") for j in m["joints"]):
            continue
        bodies = {g: [x for x in A["groups"][g] if x < N] for g in m["groups"]}
        if any(not v for v in bodies.values()):
            continue
        mine = {x for v in bodies.values() for x in v}
        g0 = m["ground"]
        anchor = min(bodies[g0], key=lambda i: (len(byrep[L.inst[i][2]]), -np.prod(L.hi[i] - L.lo[i])))
        for cand in byrep[L.inst[anchor][2]]:
            if cand in mine or cand in taken:
                continue
            T0 = L.inst[cand][3] @ np.linalg.inv(L.inst[anchor][3])
            maps, Ts, ok, imap = {}, {}, True, {}
            for g, insts in bodies.items():
                a_ = min(insts, key=lambda i: (len(byrep[L.inst[i][2]]), -np.prod(L.hi[i] - L.lo[i])))
                guess = T0[:3, :3] @ ctr(a_) + T0[:3, 3]
                best = None
                for y in byrep[L.inst[a_][2]]:
                    if y in mine or y in taken or np.linalg.norm(ctr(y) - guess) > 600:
                        continue
                    Tg = L.inst[y][3] @ np.linalg.inv(L.inst[a_][3])
                    mp, pr = [], {}
                    for i in insts:
                        tgt = (Tg @ L.inst[i][3])[:3, 3]
                        hit = [z for z in byrep[L.inst[i][2]] if z not in mine and np.linalg.norm(L.inst[z][3][:3, 3] - tgt) < 2.0]
                        if hit:
                            mp.append(hit[0])
                            pr[i] = hit[0]
                    if len(mp) >= 0.8 * len(insts) and (best is None or len(mp) > len(best[1])):
                        best = (Tg, mp, pr)
                if best is None:
                    ok = False
                    break
                Ts[g], maps[g] = best[0], best[1]
                imap.update(best[2])
            if not ok:
                continue
            allm = [x for v in maps.values() for x in v]
            if len(set(allm)) != len(allm):
                continue
            gid = {g: nid + k for k, g in enumerate(m["groups"])}
            js, worst = [], 0.0
            for j in m["joints"]:
                T1, T2 = Ts[j["g1"]], Ts[j["g2"]]
                jj = dict(j, g1=gid[j["g1"]], g2=gid[j["g2"]],
                          p=T1[:3, :3] @ j["p"] + T1[:3, 3], d=T1[:3, :3] @ j["d"],
                          p2=T2[:3, :3] @ j["p2"] + T2[:3, 3], d2=T2[:3, :3] @ j["d2"], keys=[])
                if j["kind"] == "P":
                    jj["R1_0"], jj["R2_0"] = np.eye(3), np.eye(3)      # the copy's drawn pose is its reference
                if j["kind"] == "P":
                    # how far the copy's rod sits from where the template's rod would be (stroke position)
                    v = (T2[:3, :3] @ j["p"] + T2[:3, 3]) - (T1[:3, :3] @ j["p"] + T1[:3, 3])
                    jj["pair_shift"] = -v
                    j["pair_shift"] = T1[:3, :3].T @ v
                if j.get("free_dir") is not None:
                    jj["free_dir"] = T1[:3, :3] @ np.asarray(j["free_dir"], float)
                    jj["free_inst"] = imap.get(j.get("free_inst"))
                poses = {gid[j["g1"]]: (np.eye(3), np.zeros(3)), gid[j["g2"]]: (np.eye(3), np.zeros(3))}
                worst = max(worst, float(np.abs(joint_residual(jj, poses)).max()))
                js.append(jj)
            if worst > 1.0:
                log(f"design reuse rejected (joints do not close, {worst:.2f})")
                continue
            # take the mapped parts out of wherever the contact rules had put them
            moved = set(allm)
            for g in list(A["groups"]):
                if any(x in moved for x in A["groups"][g]):
                    A["groups"][g] = [x for x in A["groups"][g] if x not in moved]
            for g in m["groups"]:
                A["groups"][gid[g]] = list(maps[g])
            for mm in out:
                mm["groups"] = [g for g in mm["groups"] if A["groups"].get(g)]
                mm["joints"] = [j for j in mm["joints"] if A["groups"].get(j["g1"]) and A["groups"].get(j["g2"])]
                if mm["ground"] not in mm["groups"] and mm["groups"]:
                    mm["ground"] = mm["groups"][0]
            out = [mm for mm in out if len(mm["groups"]) > 1 and mm["joints"]]
            out.append(dict(groups=[gid[g] for g in m["groups"]], ground=gid[g0], joints=js, Lsc=m["Lsc"],
                            source="reuse", dof=m.get("dof", 1)))
            taken |= moved
            nid += 100
            log(f"design reuse: copied a {len(m['groups'])}-body mechanism onto another station ({len(allm)} parts)")
    return out


def _set_inst_pose(L, x, M):
    p_, n_, r_, _ = L.inst[x]
    L.inst[x] = (p_, n_, r_, M)
    V = L.mesh[r_][0] @ M[:3, :3].T + M[:3, 3]
    L.lo[x], L.hi[x] = V.min(0), V.max(0)


def relocate_workpieces(L, res, A, clusters, pairs):
    copied = {i for i, j in pairs} | {j for i, j in pairs}
    owner = {}                                   # ghost instance -> (cluster, A-side instance)
    for c in clusters:
        for i, j in zip(c["insts"], c["partner"]):
            owner[j] = (c, i)
    rel = A.setdefault("relocate", {})
    newc = A.setdefault("relocated_contacts", {})
    for x in range(len(L.inst)):
        if x in copied or x in rel or not WORKPIECE.search(L.names[x]):
            continue
        hits = [(k, owner[k[0] if k[1] == x else k[1]]) for k in res if x in k and (k[0] if k[1] == x else k[1]) in owner]
        if not hits:
            continue
        c = hits[0][1][0]
        Ti = np.linalg.inv(c["T"])
        M = Ti @ L.inst[x][3]
        _set_inst_pose(L, x, M)
        rel[x] = M
        R, t = Ti[:3, :3], Ti[:3, 3]
        for k, (c2, i) in hits:
            if c2 is not c:
                continue
            cc = res[k]
            g = k[1] if k[0] == x else k[0]                     # ghost partner
            # contact seen from the first pose: points / normals moved back with the body
            sideX = ("P", "N", "faces_i") if k[0] == x else ("Pb", "Nb", "faces_j")
            sideG = ("Pb", "Nb", "faces_j") if k[0] == x else ("P", "N", "faces_i")
            d = {}
            if "P" in cc:
                PX, NX = cc[sideX[0]] @ R.T + t, cc[sideX[1]] @ R.T
                PG, NG = cc[sideG[0]] @ R.T + t, cc[sideG[1]] @ R.T
            key = (min(x, i), max(x, i))
            if key[0] == i:
                d = {"faces_i": cc[sideG[2]], "faces_j": cc[sideX[2]]}
                if "P" in cc:
                    d.update(P=PG, N=NG, Pb=PX, Nb=NX)
            else:
                d = {"faces_i": cc[sideX[2]], "faces_j": cc[sideG[2]]}
                if "P" in cc:
                    d.update(P=PX, N=NX, Pb=PG, Nb=NG)
            res[key] = d
            newc[key] = d


def apply_relocations(L, res, A):
    for x, M in A.get("relocate", {}).items():
        _set_inst_pose(L, x, M)
    res.update(A.get("relocated_contacts", {}))


# ------------------------------------------------------------------ main
def assess(wd, log=print, max_sweeps=None, only=None, progress=None, workers=None):
    L, res = al.load(wd)
    L._wd = wd
    import io, contextlib
    prep = os.path.join(wd, "assess_prep.pkl")
    if os.path.exists(prep) and os.path.getmtime(prep) > os.path.getmtime(os.path.join(wd, "contacts.pkl")):
        A, mechs, ghosts = pickle.load(open(prep, "rb"))
        apply_relocations(L, res, A)
        for gq in ghosts:
            L.lo[gq] = np.full(3, 1e9)
            L.hi[gq] = np.full(3, 1e9 + 1)
        hide_flex(L)
        try:
            import workpiece, json as _json
            _ovp = os.path.join(wd, "overrides.json")
            workpiece.install(wd, L, res, _json.load(open(_ovp, encoding="utf-8")) if os.path.exists(_ovp) else None)
        except Exception:
            pass
        log(f"mechanisms {len(mechs)}  (keyframe ghosts hidden: {len(ghosts)}, cached)")
        return _assess_loop(L, A, res, mechs, log, max_sweeps, only, progress, workers)
    if progress:
        progress(0.15, "依接觸面推斷軸承、銷軸、氣壓缸、滑軌…")
    with contextlib.redirect_stdout(io.StringIO()):
        ov = None
        ovp = os.path.join(wd, "overrides.json")
        if os.path.exists(ovp):                       # user corrections (screw pivots switched on / off)
            import json
            try:
                ov = json.load(open(ovp, encoding="utf-8"))
            except Exception:
                ov = None
        import workpiece
        workpiece.install(wd, L, res, ov)             # by name, by structure (rests on rollers), or as the user said
        A = al.analyze(L, res, log=lambda *a: None, overrides=ov)
        if progress:
            progress(0.6, "拆分成獨立機構、計算自由度")
        M = al.mechanisms(L, A)
    if progress:
        progress(0.8, "比對同一組件的不同姿態（推斷氣缸行程）")
    N = A["N"]
    mechs = [dict(m, source="geometry") for m in M]
    # keyframe mechanisms (same sub-assembly drawn in two poses)
    ghosts = set()
    for k, pairs in find_copies(L):
        frame, cl = bodies_from_pairs(L, pairs)
        if not cl:
            continue
        allb, js = joints_between(L, cl, frame)
        js = [j for j in js if j["kind"] in ("R", "P")]
        if not js:
            continue
        gid = [950000 + 100 * k + b for b in range(len(allb))]
        for b, B in enumerate(allb):
            A["groups"][gid[b]] = list(B["insts"]) if b else list(frame)
        joints = []
        for j in js:
            pp = j["p"] if j["p"] is not None else (L.lo[allb[j["b"]]["insts"]].min(0) + L.hi[allb[j["b"]]["insts"]].max(0)) / 2
            dd = np.asarray(j["d"], float)
            joints.append(dict(g1=gid[j["a"]], g2=gid[j["b"]], kind=j["kind"], p=pp, d=dd, p2=pp.copy(), d2=dd.copy(),
                               R1_0=np.eye(3), R2_0=np.eye(3), keys=[], travel=j["travel"],
                               label="氣壓缸 cylinder stroke（多姿態推斷）" if j["kind"] == "P" else "旋轉副（多姿態推斷）"))
        ghosts |= {b for _, b in pairs}
        # a workpiece drawn on the second pose (e.g. a drum lying on the flipped fork) is moved back to the
        # first pose with that body's motion, so it starts where it really is and ends where CAD shows it
        relocate_workpieces(L, res, A, cl, pairs)
        # the parts of these bodies leave their rule-based mechanisms
        moved = {x for B in allb[1:] for x in B["insts"]}
        mechs = [mm for mm in mechs if not any(x in moved for g in mm["groups"] for x in A["groups"][g] if x < N)]
        mechs.append(dict(groups=gid, ground=gid[0], joints=joints, Lsc=1000.0, source="keyframe", dof=1))
    mechs = transfer_designs(L, A, mechs, ghosts, log)
    for gq in ghosts:                                      # hide the second pose from every sweep
        L.lo[gq] = np.full(3, 1e9)
        L.hi[gq] = np.full(3, 1e9 + 1)
    nflex = hide_flex(L)
    log(f"mechanisms {len(mechs)}  (keyframe ghosts hidden: {len(ghosts)}, belts / cables / drag chains ignored: {nflex})")
    A["ghosts"] = sorted(int(g) for g in ghosts)
    try:
        pickle.dump((A, mechs, ghosts), open(prep, "wb"))
    except Exception:
        pass
    return _assess_loop(L, A, res, mechs, log, max_sweeps, only, progress, workers)


def apply_ignores(L, A, log=print):
    """the user's "not an obstacle" corrections (overrides.json): parts that never stop a sweep, and part
    pairs whose collision does not count (a stop block the real machine does not have)"""
    import json
    wd = getattr(L, "_wd", None)
    ov = {}
    if wd and os.path.exists(os.path.join(wd, "overrides.json")):
        try:
            ov = json.load(open(os.path.join(wd, "overrides.json"), encoding="utf-8"))
        except Exception:
            ov = {}
    parts = [int(x) for x in ov.get("ignore_parts", []) if 0 <= int(x) < len(L.inst)]
    for i in parts:
        L.lo[i] = np.full(3, 1e9)
        L.hi[i] = np.full(3, 1e9 + 1)
    A["ignore_pairs"] = sorted({tuple(sorted((int(a), int(b)))) for a, b in ov.get("ignore_pairs", [])})
    # a piece cut off a fused part (fused.py) and the rest of it were one solid: how they clear each other
    # (guide rods in their bushings) is not drawn, so they are no obstacle to each other
    split_ = sorted({tuple(sorted((int(a), int(b)))) for a, b in getattr(L, "split_parts", {}).items()})
    if parts or A["ignore_pairs"]:
        log(f"使用者指定不算障礙物：零件 {len(parts)} 個、零件組合 {len(A['ignore_pairs'])} 組")
    A["ignore_pairs"] = sorted(set(A["ignore_pairs"]) | set(split_))


def _assess_loop(L, A, res, mechs, log, max_sweeps, only=None, progress=None, workers=None):
    N = A["N"]
    apply_ignores(L, A, log)
    # sweeps only need which faces touch at the start: drop the sample points (~0.5 GB on a big layout)
    for k in list(res):
        c = res[k]
        if WORKPIECE.search(L.names[k[0]]) or WORKPIECE.search(L.names[k[1]]):
            # contacts with a workpiece keep a few points + normals (push / support direction)
            sel = slice(None, None, max(1, len(c["P"]) // 60))
            selb = slice(None, None, max(1, len(c["Pb"]) // 60))
            res[k] = {"faces_i": c["faces_i"], "faces_j": c["faces_j"], "P": c["P"][sel], "N": c["N"][sel],
                      "Pb": c["Pb"][selb], "Nb": c["Nb"][selb]}
        else:
            res[k] = {"faces_i": c["faces_i"], "faces_j": c["faces_j"]}
    import gc
    gc.collect()
    records, cache = [], {}
    # count the work first so the progress bar is honest
    plan = {}
    for mi, m in enumerate(mechs):
        if only is not None and mi not in only:
            continue
        p0 = {g: (np.eye(3), np.zeros(3)) for g in m["groups"]}
        nl = mobility(m["joints"], m["groups"], m["ground"], p0, m["Lsc"], m.get("belts"))
        plan[mi] = (nl, choose_drivers(m, nl, p0) if len(nl) else [])
        m["_null0"] = np.asarray(nl)            # every sweep of this mechanism starts from this pose
    A["_mechs"] = [dict(groups=list(mm["groups"]), ground=mm["ground"]) for mm in mechs]
    # which of these motions a motor / cylinder really drives (actuation.py); the rest are passive
    try:
        import actuation
        drives, trans = actuation.classify(L, A, mechs, plan, log=log)
    except Exception as e:
        log(f"drive-source analysis skipped: {e!r}"[:160])
        drives, trans = {}, {}
    tasks = []
    for mi, m in enumerate(mechs):
        if only is not None and mi not in only:
            continue
        null, drivers = plan[mi]
        if len(null) == 0:
            records.append(dict(mech=mi, status="locked", note="自由度 0（剛性連接）",
                                parts=al.gname(A, m["groups"][0], 3)))
            continue
        tasks += [(mi, di) for di in drivers]
    if max_sweeps:
        tasks = tasks[:max_sweeps]
    total = max(1, len(tasks))
    out = {}
    t0 = time.time()
    # memory per worker grows with the biggest mechanism (its dense motion matrices: 6 unknowns per body,
    # a 900-body printer frame needs several GB per worker; the fixed 0.9 GB estimate opened 6 workers on
    # 6 GB and the machine went into paging)
    nmax = max((len(mechs[mi]["groups"]) for mi, _ in tasks), default=0)
    per = 0.9 + 3.5e-8 * (6 * nmax) ** 2 + (0.8 if nmax > 300 else 0.0)
    nw = workers if workers is not None else n_workers(per_gb=per)
    import gpu
    dev = gpu.enable()
    log(f"碰撞計算：{'GPU ' + dev if dev != 'CPU' else 'CPU（' + (gpu.why() or '未知原因') + '）'}")
    if nw > 1 and len(tasks) > 1:
        import parallel
        log(f"平行運算：{nw} 個核心（電腦共 {os.cpu_count()} 個執行緒，可用記憶體 {_avail_mem_gb():.1f} GB，"
            f"每個核心約需 0.9 GB；關閉其他程式可多開幾個）")
        import threading
        import shutil
        run_dir = os.path.join(L._wd, "_running")
        shutil.rmtree(run_dir, ignore_errors=True)
        state = {"k": 0, "stop": threading.Event()}
        lock = threading.Lock()

        def detail():
            # the count, and what the cores are sweeping right now and for how long
            s_ = f"掃描可動部件 {state['k']}/{total}（{nw} 核心並行）"
            now, cur = time.time(), []
            try:
                for fn in os.listdir(run_dir):
                    try:
                        b_ = json.load(open(os.path.join(run_dir, fn), encoding="utf-8"))
                        cur.append((now - b_["t"], b_["parts"] or b_["label"]))
                    except Exception:
                        pass
            except OSError:
                pass
            if cur:
                cur.sort(reverse=True)
                fmt = lambda t: f"{int(t // 60)} 分 {int(t % 60)} 秒" if t >= 60 else f"{int(t)} 秒"
                s_ += "　正在掃描：" + "；".join(f"{n}（{fmt(t)}）" for t, n in cur[:4])
            return s_

        def beat():                          # keeps the progress page alive during long sweeps
            while not state["stop"].wait(2.0):
                if progress:
                    with lock:
                        progress(state["k"] / total, detail(), state["k"] or None, total)
        hb = threading.Thread(target=beat, daemon=True)
        hb.start()
        try:
            for k, (key, rec, line) in enumerate(parallel.run_sweeps(L, A, res, mechs, plan, tasks, nw)):
                out[key] = rec
                if line:
                    log(line)
                state["k"] = k + 1
                if progress:
                    with lock:
                        progress((k + 1) / total, detail(), k + 1, total)
        finally:
            state["stop"].set()
            hb.join(5)
            shutil.rmtree(run_dir, ignore_errors=True)
    else:
        for k, (mi, di) in enumerate(tasks):
            if progress:
                progress(k / total, f"掃描可動部件 {k + 1}/{total}（機構 {mi + 1}，{mechs[mi]['joints'][di]['label'][:20]}）", k, total)
            rec, line = sweep_driver(L, A, res, mechs[mi], mi, plan[mi][1], di, cache)
            out[(mi, di)] = rec
            if line:
                log(line + f"  total {time.time() - t0:.0f}s")
    for t in tasks:
        if out.get(t) is not None and t in drives:
            out[t]["drive"] = drives[t]
    records += [out[t] for t in tasks if out.get(t) is not None]
    kept = sum(1 for r in records if r.get("kept"))
    if kept:
        log(f"沿用先前相同機構的掃描結果：{kept} / {len(records)}")
    if not max_sweeps and not only and getattr(L, "_wd", None):
        try:                                   # for the next version of this file
            pickle.dump({r["_key"]: r for r in records if r.get("_key")}, open(os.path.join(L._wd, "sweep_keys.pkl"), "wb"))
        except Exception:
            pass
    if not max_sweeps and not only:
        try:
            extra = single_part_rollers(L, A, records)
            if extra and drives:
                import actuation
                for r in extra:
                    i = r["groups"][r["moving"][0]][0]
                    t_ = trans.get(("i", int(i)))
                    if actuation.POWERED_NAME.search(L.names[i]) or t_:
                        r["drive"] = {"powered": True, "by": [t_[0]] if t_ else [], "via": "馬達→" + t_[1] if t_ else "名稱標示為動力滾筒",
                                      "conf": 0.8, "why": "名稱標示為動力滾筒" if not t_ else f"由 {t_[0]} 帶動（馬達→{t_[1]}）"}
                    elif any(d.get("powered") is not None for d in drives.values()):
                        r["drive"] = {"powered": False, "by": [], "via": "", "conf": 0.6,
                                      "why": "無動力滾筒：沒有鏈輪／皮帶輪連到馬達，只會被工件帶著轉"}
            if extra:
                log(f"single-part rollers (rotate about their own axis): {len(extra)}")
            records = records + extra
        except Exception as e:
            log(f"single-part roller detection failed: {e!r}"[:160])
    return records, mechs, A


def _line_tri_dist(T, p, d):
    """smallest distance from the line (p, d) to each triangle"""
    q = T - p                                           # (n, 3, 3)
    ax = q @ d
    rad = q - ax[..., None] * d                          # components across the axis: a 2-D problem
    e1 = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    P2 = np.stack([rad @ e1, rad @ e2], axis=2)          # (n, 3, 2): triangle seen along the axis
    A_, B_ = P2, np.roll(P2, -1, axis=1)
    E = B_ - A_
    t = np.clip(-(A_ * E).sum(2) / np.maximum((E * E).sum(2), 1e-12), 0, 1)
    dist = np.linalg.norm(A_ + t[..., None] * E, axis=2).min(1)
    cr = E[:, :, 0] * (-A_[:, :, 1]) - E[:, :, 1] * (-A_[:, :, 0])
    inside = np.all(cr >= 0, axis=1) | np.all(cr <= 0, axis=1)
    return np.where(inside, 0.0, dist), ax.min(1), ax.max(1)


def clear_of_swept_solid(L, A, N, g, p, d, margin=1.0, w=4.0):
    """True when a body turning about (p, d) cannot touch anything, decided without a sweep.

    Whatever the angle, the body stays inside its own solid of revolution (largest radius per slice along the
    axis).  If every other part stays outside that solid by `margin`, no collision is possible.  Parts that
    are round about the axis are left out of the solid (turning them changes nothing).  Used for the many
    identical conveyor rollers: it replaces the whole geometry set-up and 36 collision checks by one pass
    over the triangles nearby.  Any doubt (something touches the solid) -> False -> normal sweep."""
    mov = [x for x in A["groups"][g] if x < N]
    act = [x for x in mov if not axisym_instance(L, x, p, d)]
    if not act:
        return True
    T = np.vstack([L.world_tris(x) for x in act])
    q = T.reshape(-1, 3) - p
    ax = q @ d
    rad = np.linalg.norm(q - np.outer(ax, d), axis=1)
    a0, a1 = float(ax.min()), float(ax.max())
    nb = int(np.ceil((a1 - a0) / w)) + 1
    ta, tr = ax.reshape(-1, 3), rad.reshape(-1, 3).max(1)
    lo_b = np.clip(((ta.min(1) - a0) // w).astype(int), 0, nb - 1)
    hi_b = np.clip(((ta.max(1) - a0) // w).astype(int), 0, nb - 1)
    prof = np.full(nb, -np.inf)
    for s_ in range(int((hi_b - lo_b).max()) + 1):
        sel = (hi_b - lo_b) >= s_
        np.maximum.at(prof, lo_b[sel] + s_, tr[sel])
    pm = np.maximum(prof, np.maximum(np.r_[-np.inf, prof[:-1]], np.r_[prof[1:], -np.inf]))
    tab = [pm]
    while (1 << len(tab)) <= nb:
        prev, h = tab[-1], 1 << (len(tab) - 1)
        tab.append(np.maximum(prev, np.r_[prev[h:], np.full(h, -np.inf)]))
    tabs = np.stack(tab)
    rmax = float(prof.max())
    # everything else near the axis segment
    c0, c1 = p + a0 * d, p + a1 * d
    lo, hi = np.minimum(c0, c1) - rmax - margin, np.maximum(c0, c1) + rmax + margin
    mine = set(mov)
    ghosts = set(A.get("ghosts", []))
    for i in np.nonzero(np.all((L.lo <= hi) & (L.hi >= lo), axis=1))[0]:
        i = int(i)
        if i in mine or i in ghosts or i >= N:
            continue
        S_ = L.world_tris(i)
        S_ = S_[np.all((S_.max(1) >= lo) & (S_.min(1) <= hi), axis=1)]
        if not len(S_):
            continue
        dist, s0, s1 = _line_tri_dist(S_, p, d)
        k = (s1 >= a0) & (s0 <= a1) & (dist <= rmax + margin)
        if not k.any():
            continue
        b0 = np.clip(((s0[k] - a0) // w).astype(int), 0, nb - 1)
        b1 = np.clip(((s1[k] - a0) // w).astype(int), 0, nb - 1)
        ln = np.floor(np.log2(np.maximum(b1 - b0 + 1, 1))).astype(int)
        rq = np.maximum(tabs[ln, b0], tabs[ln, b1 - (1 << ln) + 1])
        if (dist[k] <= rq + margin).any():
            return False
    return True


ROLLER = re.compile(r"滚筒|滾筒|辊筒|輥筒|辊子|輥子|roller", re.I)
ROLLER_NOT = re.compile(r"轴(?!承)|軸(?!承)|支架|骨架|座|架|frame|bracket|shaft|holder|mount", re.I)


def single_part_rollers(L, A, records):
    """Conveyor rollers bought as one part (shaft, bearings and tube in a single solid, e.g. the tapered
    rollers of a bend).  Nothing inside them can be told apart, so the whole part is shown turning about
    its own axis.  It is round about that axis, so turning cannot collide with anything."""
    import fasteners
    N = A["N"]
    moving = set()
    for r in records:
        for g in r.get("moving", []):
            moving.update(r["groups"].get(g, r["groups"].get(int(g), [])))
    out = []
    for i in range(N):
        nm = L.names[i]
        if i in moving or not ROLLER.search(nm) or ROLLER_NOT.search(nm):
            continue
        ax = fasteners.part_axis(L, i)
        if ax is None or not (12.0 <= ax["rmax"] <= 150.0) or ax["a1"] - ax["a0"] < 150.0:
            continue
        if abs(ax["d"][1]) > 0.35:                       # conveyor rollers lie flat
            continue
        if ax["lat"] > 1.6 * ax["rmax"] + 20.0:           # not compact around the axis: a frame, not a roller
            continue
        d = ax["d"] / np.linalg.norm(ax["d"])
        p = ax["o"] + d * (ax["a0"] + ax["a1"]) / 2
        gid = 10_000_000 + i
        track = []
        for deg in range(-360, 361, 15):
            c, s_ = np.cos(np.radians(deg)), np.sin(np.radians(deg))
            K = np.array([[0, -d[2], d[1]], [d[2], 0, -d[0]], [-d[1], d[0], 0]])
            R = np.eye(3) + s_ * K + (1 - c) * (K @ K)
            track.append((float(deg), {gid: (R.tolist(), (p - R @ p).tolist())}))
        out.append(dict(driver="旋轉副 revolute（整支滾筒）", kind="R", parts=nm.split("_默认")[0][:40], tested="360°",
                        plus=360.0, minus=-360.0, initial=[], payload={}, status="free",
                        note="整支滾筒是單一零件（內含軸承），視為繞自身軸線旋轉；外形對稱，旋轉不會碰到其他零件",
                        mech=-1, copies=1, reused=False, di=None, drv_groups=[], moving=[gid],
                        pivot=p.tolist(), axis=d.tolist(), groups={gid: [int(i)]}, track=track))
    return out


# bumped whenever the sweep itself changes, so results of an older program are not taken over
SWEEP_VER = "44"


def sweep_key(L, A, m, drv, di, drivers, moving, riders, reach, twist=None, idx=None, margin=60.0):
    """What a sweep's result depends on: the machine's definition and the parts in reach of its motion
    (their shape, place and name).  Equal keys -> equal results, so an earlier run's record can be used."""
    import fingerprint as fpm
    N = A["N"]
    allm = sorted({x for g in moving for x in A["groups"][g] if x < N} | {x for xs in riders.values() for x in xs})
    lo, hi = L.lo[allm].min(0), L.hi[allm].max(0)
    if drv["kind"] == "R":
        c = (lo + hi) / 2
        rad = np.linalg.norm(hi - lo) / 2 + np.linalg.norm(np.cross(c - np.asarray(drv["p"], float), np.asarray(drv["d"], float)))
        lo, hi = c - rad, c + rad
    else:
        dd = np.asarray(drv["d"], float)
        dd = dd / np.linalg.norm(dd)
        r_ = float(reach or 300.0)
        lo, hi = np.minimum(lo, np.minimum(lo + dd * r_, lo - dd * r_)), np.maximum(hi, np.maximum(hi + dd * r_, hi - dd * r_))
    lo, hi = lo - margin - 5, hi + margin + 5
    near = np.nonzero(np.all((L.lo <= hi) & (L.hi >= lo), axis=1))[0]
    insts = sorted(set(int(i) for i in near) | set(allm))
    # the rest of the machine matters only through how the moving bodies move (their twist) and the
    # joints that touch them: a conveyor's 40 rollers are one machine, and moving one roller must not make
    # the other 39 count as changed
    # bodies are named by their lowest part number, not by their group id (group ids are not stable
    # from one run to the next)
    mv = set(moving)
    cid = lambda g: int(min(A["groups"][g])) if A["groups"].get(g) else -1
    jd = lambda j: (cid(j["g1"]), cid(j["g2"]), j["kind"], j["p"], j["d"], j.get("p2"), j.get("d2"), j.get("travel"), j.get("label"))
    js = sorted((jd(j) for j in m["joints"] if j["g1"] in mv or j["g2"] in mv), key=str)
    tw = sorted((cid(g), np.round(np.asarray(twist).reshape(-1, 6)[idx[g]], 5)) for g in moving) if twist is not None else None
    bear = sorted(int(b) for b in A.get("bear", {}) if b in set(insts))
    return fpm.digest(dict(
        code=SWEEP_VER,
        groups=sorted(sorted(int(x) for x in A["groups"][g]) for g in moving),
        ground=cid(m["ground"]), driver=jd(drv), twist=tw,
        joints=js, source=m.get("source"), Lsc=m.get("Lsc"),
        riders=sorted((cid(g), sorted(int(x) for x in xs)) for g, xs in riders.items()),
        reach=reach, parts=[(i, fpm.named(L, i), bool(WORKPIECE.search(L.names[i])), bool(L.lo[i][0] > 1e8)) for i in insts],
        bear=bear, ghosts=sorted(int(g) for g in A.get("ghosts", []) if g in set(insts)),
        ignore=sorted(tuple(p) for p in A.get("ignore_pairs", []) if p[0] in set(insts) or p[1] in set(insts))))


def reuse_record(r0, A, m, mi, di, key):
    """an earlier run's record for this machine, with its body (group) ids changed to this run's"""
    import copy
    N = A["N"]
    r = copy.deepcopy(r0)
    now = {int(g): [int(x) for x in A["groups"][g] if x < N] for g in m["groups"]}
    by_min = {min(v): g for g, v in now.items() if v}
    gm = {int(g): by_min.get(min(v)) for g, v in (r0.get("groups") or {}).items() if v}
    f = lambda g: gm.get(int(g), int(g)) if gm.get(int(g)) is not None else int(g)
    for k in ("moving", "drv_groups"):
        if r.get(k) is not None:
            r[k] = [f(g) for g in r[k]]
    if r.get("ground") is not None:
        r["ground"] = f(r["ground"])
    for pay in (r.get("payload") or {}).values():
        if pay.get("groups"):
            pay["groups"] = {f(g): v for g, v in pay["groups"].items()}
        for k in ("release", "pickup"):
            if pay.get(k) and pay[k].get("pose"):
                pay[k]["pose"] = {f(g): v for g, v in pay[k]["pose"].items()}
    I3 = (np.eye(3).tolist(), [0.0, 0.0, 0.0])
    if r.get("track"):                 # every body of the machine as it is now (the others stand still)
        r["track"] = [(s_, (lambda P2: {g: P2.get(g, I3) for g in now})({f(g): v for g, v in P_.items()}))
                      for s_, P_ in r["track"]]
    r.update(mech=mi, di=di, groups=now, kept=True, _key=key)
    return r


_last_key = [None]


def _prev_sweeps(L):
    import fingerprint as fpm
    wd = getattr(L, "_wd", None)
    return fpm.prev_file(wd, "sweep_keys.pkl") if wd else None


def sweep_driver(L, A, res, m, mi, drivers, di, cache):
    """Sweep one driver of mechanism mi over its whole range. Returns (record or None, log line).
    A machine that is unchanged since an earlier run of a similar file takes that run's record."""
    _last_key[0] = None
    trace = os.environ.get("KINESIM_SWEEP_TRACE")        # diagnostics: one line per sweep, start and end
    if trace:
        t_ = time.time()
        with open(trace, "a", encoding="utf-8") as f_:
            f_.write(f"START {os.getpid()} {mi} {di} {m['joints'][di]['label']} | {al.gname(A, m['joints'][di]['g1'], 3)} | {al.gname(A, m['joints'][di]['g2'], 3)}" + chr(10))
    rec, line = _sweep_driver(L, A, res, m, mi, drivers, di, cache)
    if trace:
        with open(trace, "a", encoding="utf-8") as f_:
            f_.write(f"END {os.getpid()} {mi} {di} {time.time() - t_:.1f}s {line}" + chr(10))
    if rec is not None:
        # always this sweep's own key (a record copied from an identical roller must not keep the key of
        # the roller it was copied from)
        if _last_key[0]:
            rec["_key"] = _last_key[0]
        else:
            rec.pop("_key", None)
    return rec, line


def reduced_mechanism(m, moving):
    """The part of a big mechanism that one driver moves.  A 900-body printer frame is one mechanism, but
    each of its drivers moves a handful of bodies; every motion solve and drift correction was a dense
    problem over all 900 (5400 unknowns: 5-35 s each).  Kept: the moving bodies, the bodies they are
    jointed or belted to (welded where they stand) and the ground.  The joints are the original ones, so
    everything the sweep reads from them (screw / slide / pin exclusions) stays as it was."""
    ms = set(moving)
    G = m["ground"]
    if len(m["groups"]) <= 120 or 3 * len(ms) > len(m["groups"]):
        return None
    keep = [j for j in m["joints"] if j["g1"] in ms or j["g2"] in ms]
    bnd = {g for j in keep for g in (j["g1"], j["g2"]) if g not in ms and g != G}
    belts = []
    for ch in m.get("belts") or []:
        try:
            gs = {sp[0][0] for sp in ch} | {sp[1][0] for sp in ch}
        except Exception:
            return None
        if gs & ms:
            belts.append(ch)
            bnd |= {g for g in gs if g not in ms and g != G}
    z = np.zeros(3)
    welds = [dict(kind="W", g1=G, g2=g, p=z, d=np.array([0.0, 0.0, 1.0]), p2=z, d2=np.array([0.0, 0.0, 1.0]),
                  label="固定（縮減機構）") for g in sorted(bnd)]
    groups = [g for g in m["groups"] if g in ms or g in bnd or g == G]
    m2 = dict(m, groups=groups, joints=keep + welds, belts=belts or None, _null0=None, _full=m)
    return m2


def _sweep_driver(L, A, res, m, mi, drivers, di, cache):
    N = A["N"]
    poses0 = {g: (np.eye(3), np.zeros(3)) for g in m["groups"]}
    drv = m["joints"][di]
    locks = [m["joints"][k] for k in drivers if k != di]
    S = LockedSweeper(L, A, res, m, drv, locks=locks)
    x = S.solve_twist(poses0)
    if x is None:
        return None, None
    tw = x.reshape(-1, 6)
    mag = np.linalg.norm(tw[:, :3], axis=1) * m["Lsc"] + np.linalg.norm(tw[:, 3:], axis=1)
    moving = [m["groups"][k] for k in np.nonzero(mag > 1e-6 * mag.max())[0]]
    ghosts_ = set(A.get("ghosts", []))
    if any(x in ghosts_ for g in moving for x in A["groups"][g] if x < N):
        return None, None        # duplicate drawing of a keyframe pose: assessed through the keyframe mechanism
    mi_ = [x for g in moving for x in A["groups"][g] if x < N]
    # parts left out of the sweeps (belts, drag-chain links, assembly aids) ride along unchecked; only a
    # motion of nothing but such parts is not swept
    if not mi_ or np.all(np.abs(L.lo[mi_]) > 1e8):
        return None, None
    xs = x
    m_r = reduced_mechanism(m, moving) if os.environ.get("KINESIM_NO_REDUCE") != "1" else None
    if m_r is not None:
        js_r = {id(j) for j in m_r["joints"]}
        S_r = LockedSweeper(L, A, res, m_r, drv, locks=[j for j in locks if id(j) in js_r])
        S_r._gang_k = tuple(id(j) for j in S_r.locks)
        S_r._gang = [S.gang_rate(j) for j in S_r.locks]
        x_r = S_r.solve_twist({g: (np.eye(3), np.zeros(3)) for g in m_r["groups"]})
        if x_r is not None:
            # the same motion as in the whole mechanism (else keep the whole one)
            X, Xr = x.reshape(-1, 6), x_r.reshape(-1, 6)
            ix = {g: k for k, g in enumerate(m["groups"])}
            tol_ = 1e-4 * max(1.0, np.abs(X).max())
            bad = [g for k, g in enumerate(m_r["groups"]) if np.abs(X[ix[g]] - Xr[k]).max() > tol_]
            if not bad:
                S, xs = S_r, x_r
            elif drv["g1"] not in bad and drv["g2"] not in bad and len(bad) < len(moving):
                # the two solutions differ only on bodies whose motion is barely fixed (a toolhead hanging on
                # one rod line, held only by belt clamps, swinging along with the bed's lead screws): they
                # are not driven by this joint.  Hold them where they are and sweep the rest; accepted only
                # if every other body still moves exactly as in the whole mechanism.
                # (a body tied in by a belt alone has no joint to fix its own turning: it is compared with
                # nothing and keeps riding along, held still it would stop the belt)
                jointed = {g for j in m["joints"] for g in (j["g1"], j["g2"])}
                hold = {g for g in bad if g in jointed}
                firm = [g for g in moving if g not in hold]
                m_r2 = reduced_mechanism(m, firm) if hold else None
                if m_r2 is not None:
                    js_r2 = {id(j) for j in m_r2["joints"]}
                    S_r2 = LockedSweeper(L, A, res, m_r2, drv, locks=[j for j in locks if id(j) in js_r2])
                    S_r2._gang_k = tuple(id(j) for j in S_r2.locks)
                    S_r2._gang = [S.gang_rate(j) for j in S_r2.locks]
                    x_r2 = S_r2.solve_twist({g: (np.eye(3), np.zeros(3)) for g in m_r2["groups"]})
                    if x_r2 is not None:
                        X2 = x_r2.reshape(-1, 6)
                        if all(np.abs(X[ix[g]] - X2[k]).max() <= tol_ for k, g in enumerate(m_r2["groups"])
                               if g in firm and g in jointed):
                            S, xs, moving = S_r2, x_r2, firm
    if drv["kind"] in ("R", "P") and len(moving) == 1 and m["source"] != "keyframe":
        S._const = xs
    elif m["source"] != "keyframe" and os.environ.get("KINESIM_NO_TREE") != "1":
        try:
            st0 = drv.get("travel") or 300.0
            S.try_tree(2 * np.pi if drv["kind"] == "R" else float(st0))
        except Exception:
            S._tree = None
    # mechanisms whose base is part of one of our moving bodies ride along with that body
    riders = {}
    mine = set(m["groups"])
    for g in moving:
        gi = {x for x in A["groups"][g] if x < N}
        for m2 in A.get("_mechs", []):
            if m2 is m or mine & set(m2["groups"]):
                continue
            base = {x for x in A["groups"].get(m2["ground"], []) if x < N}
            if base & gi:
                riders.setdefault(g, []).extend(x for g2 in m2["groups"] if g2 != m2["ground"]
                                               for x in A["groups"][g2] if x < N)
    S.riders = riders
    if drv["kind"] != "R":
        nm_ = [L.names[x] for g in moving for x in A["groups"][g] if x < N]
        st_ = drv.get("travel") if m["source"] == "keyframe" else (drive_stroke(L, A, drv, N) or stroke_of(nm_))
        S.reach = float(st_) if st_ else 300.0
    try:
        key = sweep_key(L, A, m, drv, di, drivers, moving, riders, getattr(S, "reach", None), twist=x,
                        idx={g: k for k, g in enumerate(m["groups"])})
        _last_key[0] = key
        prev = _prev_sweeps(L)
        r0 = prev.get(key) if prev else None
        same = lambda r_: sorted(i for g in r_.get("moving", []) for i in (r_.get("groups") or {}).get(g, []))
        if r0 is not None and same(r0) == sorted(x_ for g in moving for x_ in A["groups"][g] if x_ < N):
            rec = reuse_record(r0, A, m, mi, di, key)
            return rec, f"[{mi}] {drv['label'][:12]}  {rec.get('parts', '')[:40]}  -> {rec.get('status')}  （與先前結果相同，沿用）"
    except Exception:
        _last_key[0] = None
    if drv["kind"] == "R" and len(moving) == 1:
        p_, d_ = np.asarray(drv["p"], float), np.asarray(drv["d"], float) / np.linalg.norm(drv["d"])
        S.inst_skip = lambda x, p_=p_, d_=d_: axisym_instance(L, x, p_, d_)
    quick = False
    if drv["kind"] == "R" and len(moving) == 1 and not riders and m["source"] != "keyframe":
        try:
            quick = clear_of_swept_solid(L, A, N, moving[0], p_, d_)
        except Exception:
            quick = False
    if not quick:
        S.setup_geometry(moving)
    else:                                       # no geometry set-up: only what the record needs
        S.mov_inst = {g: [x for x in A["groups"][g] if x < N] for g in moving}
    names = [L.names[x] for g in moving for x in A["groups"][g] if x < N]
    stroke = None
    if drv["kind"] == "R":
        step, rng = 10.0, 360.0
        p, d = np.asarray(drv["p"], float), np.asarray(drv["d"], float) / np.linalg.norm(drv["d"])
        if len(moving) == 1 and not quick:
            def post(S_, p=p, d=d):
                changed = False
                for g in list(S_.mov_inst):
                    keep = [x for x in S_.mov_inst[g] if not axisym_instance(L, x, p, d)]
                    changed |= len(keep) != len(S_.mov_inst[g])
                    S_.mov_inst[g] = keep
                if changed:
                    S_.geo = {g: S_._pack(v) for g, v in S_.mov_inst.items()}
                trim_static_to_swept(S_, p, d)
            S.post_setup = post
            post(S)
        if all(len(v) == 0 for v in S.mov_inst.values()):
            rec = dict(mech=mi, driver=drv["label"], kind="R", parts=summ(names), tested="360°",
                       status="free", note="全部為迴轉對稱零件，旋轉不改變幾何", plus=360, minus=-360, copies=1,
                       di=di, moving=[int(g) for g in moving], pivot=p.tolist(), axis=d.tolist(),
                       groups={int(g): [int(x) for x in A["groups"][g] if x < N] for g in m["groups"]})
            rec["track"] = make_track(S, "R", 0.0, 360.0)
            return rec, None
    else:
        stroke = drv.get("travel") if m["source"] == "keyframe" else (drive_stroke(L, A, drv, N) or stroke_of(names))
        step = 2.0
        rng = stroke if stroke else 300.0
        cg = drv.get("cyl_geo") if not stroke and m.get("source") != "keyframe" else None
        if cg:
            # a cylinder known by its shape: sweep a little past the estimated travel each way
            rng = max(cg["retract"], cg["extend"]) + 20.0
        # a whole gantry (hundreds of thousands of triangles) over a long unknown travel: 5 mm steps (the
        # end point is still found to 0.2 mm by bisection); small slides keep 2 mm
        ntri = sum(len(S.geo[g][0]) for g in S.geo) if getattr(S, "geo", None) else 0
        if not stroke and ntri > 200_000:
            step = 5.0
    base = dict(di=di, ground=int(m["ground"]), drv_groups=[int(drv["g1"]), int(drv["g2"])], moving=[int(g) for g in moving], pivot=np.asarray(drv["p"], float).tolist(),
                axis=(np.asarray(drv["d"], float) / np.linalg.norm(drv["d"])).tolist(),
                groups={int(g): [int(x) for x in A["groups"][g] if x < N] for g in m["groups"]})
    sig = None if quick else signature(L, S, drv)
    if sig is not None and sig in cache:
        r0 = cache[sig]
        rec = dict(r0, mech=mi, reused=True, parts=summ(names))
        rec.update(base)
        lo_, hi_ = rec["minus"], rec["plus"]
        if drv["kind"] == "R" and rec["status"] == "free":
            lo_, hi_ = 0.0, 360.0
        rec["track"] = make_track(S, drv["kind"], lo_, hi_)
        cache[sig]["copies"] += 1
        return rec, None
    ts = time.time()
    try:
        if quick:
            # nothing fixed reaches the solid of revolution this body sweeps: it can turn all the way round
            # without any collision test (see clear_of_swept_solid)
            P0 = {g: (np.eye(3), np.zeros(3)) for g in m["groups"]}
            out = {"initial": [], "payload": {}, "moving": moving,
                   "+": {"limit": 360.0, "reason": "free", "pose": P0}, "-": {"limit": -360.0, "reason": "free", "pose": P0}}
        else:
            out = S.sweep(step, rng)
    except MemoryError as e:
        # in a pool worker under a memory ceiling: pass it up, the task is run again on fewer workers
        # (more memory each); on its own, report it like any other failure
        if os.environ.get("KINESIM_MEM_CAPPED"):
            raise
        return dict(mech=mi, driver=drv["label"], status="error", note=repr(e)[:120], parts=summ(names)), None
    except Exception as e:      # keep going on any numerical failure
        if os.environ.get("KINESIM_TRACE"):
            import traceback; traceback.print_exc()
        return dict(mech=mi, driver=drv["label"], status="error", note=repr(e)[:120], parts=summ(names)), None
    rec = classify(L, A, m, drv, out, names, rng, stroke)
    rec.update(mech=mi, copies=1, sweep_s=round(time.time() - ts, 1), reused=False)
    if drv["kind"] == "P" and drv.get("cyl_geo") and m.get("source") != "keyframe":
        geo_stroke(S, m, drv, out, rec, stroke)
    tmo = [k for k in "+-" if isinstance(out.get(k), dict) and out[k].get("reason") == "timeout"]
    if tmo:
        u_ = "°" if drv["kind"] == "R" else " mm"
        rec["note"] = (rec.get("note") or "") + "；掃描時間超過上限，只檢查到 " + "、".join(
            f"{out[k]['limit']:+.1f}{u_}" for k in tmo)
    rec.update(base)
    rec.pop("hit_pose", None)
    placed = rec.pop("_placed", False)
    lo_, hi_ = rec["minus"], rec["plus"]
    if drv["kind"] == "R" and rec["status"] == "free":
        lo_, hi_ = 0.0, 360.0
    endstop_sign = None
    pair_s = None
    if drv["kind"] != "R" and stroke and drv.get("pair_shift") is not None and np.linalg.norm(drv["pair_shift"]) > 0.5:
        # the same design drawn at another stroke position: both drawn positions lie inside one stroke
        rr = S.step({g: (np.eye(3), np.zeros(3)) for g in m["groups"]}, 1.0)
        if rr is not None:
            dd = np.asarray(drv["d"], float) / np.linalg.norm(drv["d"])
            k_ = (rr[0][drv["g2"]][1] - rr[0][drv["g1"]][1]) @ dd
            if abs(k_) > 1e-6:
                pair_s = float((np.asarray(drv["pair_shift"], float) @ dd) / k_)
    if pair_s is not None and abs(pair_s) <= stroke + 2.0 and abs(pair_s) > 0.3 * stroke:
        slack = max(0.0, stroke - abs(pair_s)) / 2
        lo_, hi_ = min(0.0, pair_s) - slack, max(0.0, pair_s) + slack
        rec["minus"], rec["plus"] = round(max(lo_, rec["minus"]), 2), round(min(hi_, rec["plus"]), 2)
        rec["note"] += f"；同設計另一台畫在 {pair_s:+.1f} mm 位置，推得行程 {lo_:.1f} ～ {hi_:.1f} mm"
        hits_in = [k for k in "+-" if out[k]["reason"] == "hit" and lo_ - 0.5 <= out[k]["limit"] <= hi_ + 0.5]
        if not hits_in and rec["status"] != "free":
            rec["status"], rec["note"] = "free", "行程內無干涉" + "".join("；" + x for x in rec["note"].split("；")[1:] if not x.startswith("可動範圍"))
        lo_, hi_ = rec["minus"], rec["plus"]
    elif drv.get("free_dir") is not None and drv.get("free_inst") is not None:
        # drawn at a stroke end: which sign of travel moves the free part away from its stop?
        gfree = next((g for g in m["groups"] if drv["free_inst"] in A["groups"][g]), None)
        gfix = drv["g1"] if gfree == drv["g2"] else drv["g2"]
        rr = S.step({g: (np.eye(3), np.zeros(3)) for g in m["groups"]}, 1.0)
        if gfree is not None and rr is not None:
            dpos = rr[0][gfree][1] - rr[0][gfix][1]
            endstop_sign = 1.0 if dpos @ np.asarray(drv["free_dir"], float) > 0 else -1.0
    if pair_s is not None and abs(pair_s) <= stroke + 2.0 and abs(pair_s) > 0.3 * stroke:
        pass
    elif endstop_sign is not None and stroke:
        lim_ = rec["plus"] if endstop_sign > 0 else -rec["minus"]
        lo_, hi_ = (0.0, min(stroke, lim_)) if endstop_sign > 0 else (-min(stroke, lim_), 0.0)
        rec["minus"], rec["plus"] = round(lo_, 2), round(hi_, 2)
        rec["note"] += f"；CAD 畫在行程端點，可往{'正' if endstop_sign > 0 else '反'}向移動 {stroke:.0f} mm"
        ends = [k for k in "+-" if out[k]["reason"] == "hit" and (out[k]["limit"] > 0) == (endstop_sign > 0)]
        if not ends and rec["status"] != "free":
            rec["status"], rec["note"] = "free", "行程內無干涉" + "".join("；" + x for x in rec["note"].split("；")[1:] if not x.startswith("可動範圍"))
    elif drv["kind"] != "R" and stroke and m.get("source") != "keyframe" and hi_ - lo_ > stroke + 0.05 and not placed:
        # a cylinder travels its stroke in total, not +-stroke around the CAD pose: anchor the window on a
        # real stop (a hit or a landing) and keep its length equal to the stroke
        mo, po = out["-"], out["+"]
        if (mo["reason"] == "hit" or mo.get("release")) and abs(lo_) <= stroke:
            lo_, hi_ = lo_, lo_ + stroke
        elif (po["reason"] == "hit" or po.get("release")) and hi_ <= stroke:
            lo_, hi_ = hi_ - stroke, hi_
        else:
            lo_, hi_ = -stroke / 2, stroke / 2
        rec["minus"], rec["plus"] = round(lo_, 2), round(hi_, 2)
        rec["note"] += f"；行程 {stroke:.0f} mm 定位於 {lo_:.1f} ～ {hi_:.1f} mm"
        if rec["status"] != "free" and not (out["-"]["reason"] == "hit" and out["-"]["limit"] >= lo_ - 1e-6) \
                and not (out["+"]["reason"] == "hit" and out["+"]["limit"] <= hi_ + 1e-6):
            rec["status"], rec["note"] = "free", "行程內無干涉" + "".join("；" + x for x in rec["note"].split("；")[1:] if not x.startswith("可動範圍"))
    if m.get("source") == "keyframe" and drv["kind"] != "R" and drv.get("travel"):
        trav = float(drv["travel"])
        reach = rec["plus"] if out["+"]["limit"] >= 0 else rec["minus"]
        if rec["status"] in ("limit", "interference", "workpiece") and abs(reach) < trav - 1.0:
            rec["status"] = "interference"
            tail = rec["note"][rec["note"].find("；"):] if "；" in rec["note"] else ""
            rec["note"] = (f"CAD 畫了 0～{trav:.0f} mm 兩個姿態，但在 {reach:.1f} mm 就發生干涉"
                           + ("（CAD 的完成姿態本身也重疊，屬設計干涉）" if cad_end_overlap(L, A, m, out) else "") + tail)
        # show the whole designed motion; parts in contact turn red from the first hit on
        lo_, hi_ = 0.0, trav
        rec["hit_from"] = float(reach)
    rec["track"] = make_track(S, drv["kind"], lo_, hi_)
    if sig is not None:
        cache[sig] = rec
    return rec, (f"[{mi}] {rec['driver'][:14]:14s} {rec['parts'][:34]:34s} -> {rec['status']:8s} "
                 f"+{rec['plus']:.1f}/{rec['minus']:.1f} {rec.get('with', '')[:50]}  ({rec['sweep_s']}s)")


def cad_end_overlap(L, A, m, out):
    """do the hit partners also overlap in the second CAD pose (the duplicated copy)?"""
    try:
        from keyframes import find_copies
        from mechanism import collide_grid, subdivide
        from simulate import penetrating
        pairs = {i: j for _, ps in find_copies(L) for i, j in ps}
        for k in "+-":
            for a_, b_ in (out[k].get("with") or []):
                ga, gb = pairs.get(a_, a_), pairs.get(b_, b_)
                A_ = subdivide(L.world_tris(ga), 30.0)[0]
                B_ = subdivide(L.world_tris(gb), 30.0)[0]
                x, y = collide_grid(A_, B_, first=False)
                if len(x) and penetrating(A_[x], B_[y]).sum() > 10:
                    return True
    except Exception:
        pass
    return False


def make_track(S, kind, lo, hi, nframes=48):
    """poses of every body from lo to hi (driver units: deg or mm), pure kinematics"""
    def walk(target):
        poses = {g: (np.eye(3), np.zeros(3)) for g in S.groups}
        out, s = [], 0.0
        n = max(1, int(np.ceil(abs(target) / ((hi - lo) / nframes + 1e-9))))
        for k in range(n):
            ds = target / n
            r = S.step(poses, np.radians(ds) if kind == "R" else ds)
            if r is None:
                break
            poses = r[0]
            s += ds
            out.append((s, poses))
        return out
    neg = walk(lo)[::-1] if lo < 0 else []
    pos = walk(hi) if hi > 0 else []
    frames = [(s, p) for s, p in neg] + [(0.0, {g: (np.eye(3), np.zeros(3)) for g in S.groups})] + pos
    # only the bodies that move: a 900-body printer frame stored 900 poses x 49 frames for every one of its
    # 384 sweeps (13 s each); readers take a missing body as standing still
    I3 = np.eye(3)
    keep = [g for g in S.groups if any(np.abs(p[g][0] - I3).max() > 1e-12 or np.abs(p[g][1]).max() > 1e-12
                                       for _, p in frames if g in p)]
    return [(float(s), {int(g): (p[g][0].tolist(), p[g][1].tolist()) for g in keep if g in p}) for s, p in frames]


def summ(names):
    c = collections.Counter(n.split("_默认")[0][:20] for n in names)
    return "、".join(f"{k}×{v}" if v > 1 else k for k, v in c.most_common(3)) + (" …" if len(c) > 3 else "")


def sweep_both(S, step, rng, kind):
    poses0 = {g: (np.eye(3), np.zeros(3)) for g in S.groups}
    S.skip_pairs = set()
    bears = set(S.A["bear"].keys())
    for (i, k) in S.res:
        if i in bears or k in bears:
            S.skip_pairs |= {(i, k), (k, i)}
    S.init_pairs = []
    S.interference(poses0, record=True)
    for a, b in S.init_pairs:
        S.skip_pairs |= {(a, b), (b, a)}
    out = {"initial": S.init_pairs}
    for sgn in (+1, -1):
        poses, s, res_ = dict(poses0), 0.0, None
        lim = rng if kind != "R" else (rng if sgn > 0 else 360 - abs(out["+"]["limit"]) if out["+"]["reason"] == "hit" else 0)
        if kind == "R" and sgn < 0 and out["+"]["reason"] != "hit":
            out["-"] = {"limit": -360.0, "reason": "free"}
            break
        while abs(s) < lim - 1e-9:
            ds = min(step, lim - abs(s)) * sgn
            r = S.step(poses, np.radians(ds) if kind == "R" else ds)
            if r is None:
                res_ = {"limit": s, "reason": "locked"}
                break
            newp = r[0]
            h = S.interference(newp)
            if h:
                lo_p, lo_s, hi_s = poses, s, s + ds
                for _ in range(5):
                    mid = (lo_s + hi_s) / 2
                    rr = S.step(lo_p, np.radians(mid - lo_s) if kind == "R" else mid - lo_s)
                    if rr is None:
                        break
                    hm = S.interference(rr[0])
                    if hm:
                        hi_s, h = mid, hm
                    else:
                        lo_s, lo_p = mid, rr[0]
                res_ = {"limit": lo_s, "reason": "hit", "with": h, "pose": lo_p}
                break
            poses, s = newp, s + ds
        out["+" if sgn > 0 else "-"] = res_ or {"limit": s, "reason": "free"}
    return out


def geo_stroke(S, m, drv, out, rec, stroke=None):
    """where a cylinder's rod can go from the pose as drawn (cylinders.geometry): back until the piston (or the
    rod's end) meets the rear cover, out until the piston meets the front cover; with a model number the
    stroke is the catalogue's and only its start comes from the piston's place.  An end the sweep found no
    stop at is cut there; without a model number or a piston the result is marked as an estimate."""
    cg = drv["cyl_geo"]
    if stroke:
        if cg["retract"] > stroke + 1.0:
            return                                # the rod's end does not fit this stroke: nothing to place it by
        cg = dict(cg, extend=max(0.0, stroke - cg["retract"]))
    gb, gr = cg["barrel"], cg["rod"]
    rr = S.step({g: (np.eye(3), np.zeros(3)) for g in m["groups"]}, 1.0)
    if rr is None or gb not in rr[0] or gr not in rr[0]:
        return
    k_ = float((rr[0][gr][1] - rr[0][gb][1]) @ np.asarray(cg["d"], float))
    if abs(k_) < 1e-6:
        return
    ext_s, ret_s = cg["extend"] / abs(k_), cg["retract"] / abs(k_)
    side_ext = "+" if k_ > 0 else "-"
    real_hits = 0
    for side, cap in ((side_ext, ext_s), ("-" if side_ext == "+" else "+", ret_s)):
        o = out[side]
        key = "plus" if side == "+" else "minus"
        if o["reason"] == "hit" and abs(o["limit"]) <= cap + 0.5:
            real_hits += 1                    # a stop (piston on a cover, a part in the way) inside the travel
            continue
        if o.get("release"):
            continue
        v = rec[key]
        rec[key] = round(min(v, cap) if side == "+" else max(v, -cap), 2)
    if not real_hits and rec.get("status") not in (None, "free"):
        rec["status"], rec["note"] = "free", "行程內無干涉"
        rec.pop("with", None)
        rec.pop("hit_inst", None)
    span = rec["plus"] - rec["minus"]
    rec["_placed"] = True                             # the window stands on the piston: not centred again later
    if stroke:
        rec["note"] = (rec.get("note") or "") + f"；型號行程 {stroke:.0f} mm，依活塞桿在缸筒內的位置定位於 {rec['minus']:.1f} ～ {rec['plus']:.1f} mm"
    elif cg.get("piston"):
        rec["tested"] = f"{span:.0f} mm（依活塞與缸筒）"
        rec["note"] = (rec.get("note") or "") + f"；行程由活塞在缸筒內可走的距離得出 {span:.0f} mm（{rec['minus']:.1f} ～ {rec['plus']:.1f} mm）"
    else:
        rec["tested"] = f"{span:.0f} mm（幾何估計）"
        rec["note"] = (rec.get("note") or "") + f"；行程依缸筒與活塞桿形狀估計約 {span:.0f} mm（{rec['minus']:.1f} ～ {rec['plus']:.1f} mm）"


def classify(L, A, m, drv, out, names, rng, stroke):
    mech_inst = {x for g in m["groups"] for x in A["groups"][g] if x < A["N"]}
    unit = "°" if drv["kind"] == "R" else " mm"
    rec = dict(driver=drv["label"], kind=drv["kind"], parts=summ(names),
               tested=(f"360{unit}" if drv["kind"] == "R" else f"±{rng:.0f}{unit}" + (("（兩個 CAD 姿態推得）" if m.get("source") == "keyframe" else "（型號行程）") if stroke else "")),
               plus=float(out["+"]["limit"]), minus=float(out["-"]["limit"]),
               initial=[(L.names[a], L.names[b]) for a, b in out.get("initial", [])][:5],
               payload=out.get("payload", {}))
    hits = []
    for k in "+-":
        if out[k]["reason"] == "hit":
            for a, b in out[k]["with"]:
                hits.append((k, a, b))
    pay_txt = ""
    if rec["payload"]:
        pnames = sorted({L.names[b].split("_默认")[0][:20] for d in rec["payload"].values() for bs in d["groups"].values() for b in bs})
        parts_ = []
        for k in sorted(rec["payload"]):
            d = rec["payload"][k]
            md_ = d.get("mode", [])
            t = {"+": "正向", "-": "反向"}[k] + ("推動" if "push" in md_ else ("" if md_ == ["pickup"] else "承載"))
            if d.get("pickup"):
                t += f"，{d['pickup']['s']:.1f}{unit.strip()} 處拾起"
            if d.get("release"):
                on = sorted({L.names[b].split("_默认")[0][:16] for b in d["release"]["on"]})
                t += f"，{d['release']['s']:.1f}{unit.strip()} 處放到 {'、'.join(on)} 上"
            parts_.append(t)
        pay_txt = f"；工件 {'、'.join(pnames)}：" + "；".join(parts_)
    if not hits:
        rec["status"] = "free"
        rec["note"] = "全範圍無干涉" + pay_txt
        return rec
    pay_all = {b for d in (rec.get("payload") or {}).values() for bs in d["groups"].values() for b in bs}
    wp_hit = sorted({L.names[b].split("_默认")[0][:16] for _, a_, b in hits if a_ in pay_all})
    partners = {b for _, _, b in hits}
    pn = sorted({L.names[b].split("_默认")[0][:24] for b in partners})
    rec["with"] = "、".join(pn[:4])
    rec["hit_inst"] = sorted({(a, b) for _, a, b in hits})[:6]
    rec["hit_pose"] = {k: out[k].get("pose") for k in "+-" if out[k]["reason"] == "hit"}
    if all(WORKPIECE.search(L.names[b]) for b in partners):
        rec["status"], rec["note"] = "workpiece", "碰到工件（可能是作業位置／放料）"
    elif all(b in mech_inst for b in partners):
        rec["status"], rec["note"] = "limit", "同機構內零件相碰（機械極限）"
    else:
        both = out["+"]["reason"] == "hit" and out["-"]["reason"] == "hit"
        span = rec["plus"] - rec["minus"]
        rec["status"] = "interference"
        rec["note"] = f"與周邊零件干涉；可動範圍 {span:.1f}{unit}" + ("（兩側都受限）" if both else "")
    rec["note"] += pay_txt
    if wp_hit:
        rec["note"] += f"；被帶動的工件碰到 {'、'.join(wp_hit)}"
    return rec


if __name__ == "__main__":
    wd = sys.argv[1]
    lim = int(sys.argv[2]) if len(sys.argv) > 2 and sys.argv[2] != "-" else None
    only = set(int(x) for x in sys.argv[3].split(",")) if len(sys.argv) > 3 else None
    tag = sys.argv[4] if len(sys.argv) > 4 else ""
    recs, mechs, A = assess(wd, max_sweeps=lim, only=only)
    pickle.dump(recs, open(f"{wd}/assessment{tag}.pkl", "wb"))
    import belts as _belts
    import dragchains as _dc
    try:
        _chains = _dc.view_data(__import__("analyze_layout").load(wd)[0], A, print)
    except Exception as e:
        print(f"drag chains skipped: {e}")
        _chains = []
    pickle.dump({"ghosts": A["ghosts"], "relocate": A.get("relocate", {}), "belts": _belts.view_data(A), "chains": _chains},
                open(f"{wd}/assessment_meta.pkl", "wb"))
    c = collections.Counter(r["status"] for r in recs)
    print("summary:", dict(c), " unique sweeps:", sum(1 for r in recs if not r.get("reused") and "sweep_s" in r))

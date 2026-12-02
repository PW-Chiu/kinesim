"""Work-cycle simulation with gravity for workpieces.

For a clamp cylinder mounted on a lift (both found by assess.py), drive the real cycle
    clamp closes -> lift goes up -> lift comes down -> clamp opens
with the mechanism kinematics, and move the workpiece (drum) quasi-statically:
  * held:     it moves with the body that carries it, as long as that motion does not drive it into
              something else (then it stays where it is and is let go)
  * pushed:   a moving part that runs into a resting workpiece takes it along
  * gravity:  after every step the workpiece must rest on something (a test 3 mm lower must touch);
              otherwise it falls straight down until it lands, on a moving part (then that part carries
              it) or on something fixed (rollers).
Contacts that already overlap in the CAD model at the start are ignored (tolerance of the drawing).
"""
import os
import pickle
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from mechanism import collide_grid, subdivide, StaticSet, mobility   # noqa: E402
from simulate import penetrating, _member                            # noqa: E402

UP = np.array([0.0, 1.0, 0.0])
CONTACT = 0.6          # mm: closer than this to something below counts as resting on it


def _ends(rec, s_home):
    lo, hi = rec["minus"], rec["plus"]
    home = lo if abs(lo - s_home) <= abs(hi - s_home) else hi
    return home, (hi if home == lo else lo)


def find_pairs(recs, mechs, A):
    """(lift record, clamp record) pairs: a pushing cylinder whose base rides on a lift that carries a workpiece"""
    out = []
    by_mech = {}
    for r in recs:
        if r.get("status") in ("locked", "error") or r.get("di") is None:
            continue
        by_mech.setdefault(r["mech"], []).append(r)
    for mi, rs in by_mech.items():
        m = mechs[mi]
        for lift in rs:
            jl = m["joints"][lift["di"]]
            lp = [d for d in (lift.get("payload") or {}).values() if d.get("release") or d.get("pickup")]
            if jl["kind"] == "R" or not lp:
                continue
            for cl in rs:
                if cl is lift:
                    continue
                jc = m["joints"][cl["di"]]
                pushes = [(k, d) for k, d in (cl.get("payload") or {}).items()
                          if set(d.get("mode", [])) & {"push", "pickup"}]
                if jc["kind"] == "R" or not pushes:
                    continue
                base = jc["g1"] if jc["g2"] in cl["moving"] else jc["g2"]
                if base not in lift["moving"]:
                    continue
                d0 = lp[0]
                s_home = d0["release"]["s"] if d0.get("release") else d0["pickup"]["s"]
                home, far = _ends(lift, s_home)
                kdir = pushes[0][0]
                closed = cl["plus"] if kdir == "+" else cl["minus"]
                opened = cl["minus"] if kdir == "+" else cl["plus"]
                out.append(dict(mech=mi, lift=lift, clamp=cl, lift_home=home, lift_far=far,
                                clamp_open=opened, clamp_closed=closed))
    return out


class World:
    """collision of one workpiece against a mechanism's bodies (posed) and the fixed surroundings"""
    def __init__(self, L, A, m, drum_ids, margin=600.0):
        N = A["N"]
        self.L = L
        self.groups = list(m["groups"])
        self.ginst = {g: [x for x in A["groups"][g] if x < N] for g in self.groups}
        mine = {x for v in self.ginst.values() for x in v} | set(drum_ids)
        D = [L.world_tris(i) for i in drum_ids]
        self.D0 = subdivide(np.vstack(D), 30.0)[0]
        allm = [x for v in self.ginst.values() for x in v]
        lo = np.minimum(L.lo[allm].min(0), L.lo[drum_ids].min(0)) - margin
        hi = np.maximum(L.hi[allm].max(0), L.hi[drum_ids].max(0)) + margin
        stat = [i for i in range(N) if i not in mine and np.all(L.lo[i] <= hi) and np.all(L.hi[i] >= lo)
                and np.all(np.abs(L.lo[i]) < 1e8)]
        T = [L.world_tris(i) for i in stat]
        S0 = subdivide(np.vstack(T), 30.0)[0] if T else np.zeros((0, 3, 3))
        k = np.all((S0.min(1) <= hi) & (S0.max(1) >= lo), 1) if len(S0) else np.zeros(0, bool)
        self.static = StaticSet(S0[k])
        self.G0 = {}
        for g, xs in self.ginst.items():
            if xs:
                self.G0[g] = subdivide(np.vstack([L.world_tris(i) for i in xs]), 30.0)[0]
        self.base = {}

    @staticmethod
    def apply(p, T):
        R, t = p
        return T @ np.asarray(R).T + np.asarray(t)

    def hits(self, Dp, poses, skip=()):
        """labels ('static' or a group) that the workpiece triangles Dp penetrate"""
        out = []
        tests = [("static", self.static)] + [(g, self.apply(poses[g], T)) for g, T in self.G0.items() if g not in skip]
        for lab, B in tests:
            base = self.base.get(lab)
            ex = (lambda a, b, base=base: _member(a.astype(np.int64) * 10_000_000 + b, base)) if base is not None else None
            a, b = collide_grid(Dp, B, excl=ex, first=True,
                                accept=lambda a, b, B=B: penetrating(Dp[a], (B.B if isinstance(B, StaticSet) else B)[b]))
            if len(a):
                out.append(lab)
        return out

    def contact_points(self, Dp, poses):
        """points of the workpiece that touch something when it is lowered by CONTACT"""
        Dd = Dp - UP * CONTACT
        pts = []
        tests = [("static", self.static)] + [(g, self.apply(poses[g], T)) for g, T in self.G0.items()]
        for lab, B in tests:
            base = self.base.get(lab)
            ex = (lambda a, b, base=base: _member(a.astype(np.int64) * 10_000_000 + b, base)) if base is not None else None
            a, b = collide_grid(Dd, B, excl=ex, first=False,
                                accept=lambda a, b, B=B: penetrating(Dd[a], (B.B if isinstance(B, StaticSet) else B)[b]))
            if len(a):
                pts.append(Dp[np.unique(a)].mean(1))
        return np.vstack(pts) if pts else np.zeros((0, 3))

    def record_base(self, Dp, poses):
        """overlaps already present in the drawing are tolerated"""
        tests = [("static", self.static)] + [(g, self.apply(poses[g], T)) for g, T in self.G0.items()]
        for lab, B in tests:
            a, b = collide_grid(Dp, B, first=False,
                                accept=lambda a, b, B=B: penetrating(Dp[a], (B.B if isinstance(B, StaticSet) else B)[b]))
            self.base[lab] = np.unique(a.astype(np.int64) * 10_000_000 + b) if len(a) else np.zeros(0, np.int64)


def _delta(prev, new):
    Rp, tp = np.asarray(prev[0]), np.asarray(prev[1])
    Rn, tn = np.asarray(new[0]), np.asarray(new[1])
    Rd = Rn @ Rp.T
    return Rd, tn - Rd @ tp


def _compose(d, p):
    Rd, td = d
    R, t = p
    return Rd @ R, Rd @ t + td


def simulate_pair(L, A, res, m, pair, log=print, step_mm=2.5):
    import assess
    W = None
    lift, cl = pair["lift"], pair["clamp"]
    p0 = {g: (np.eye(3), np.zeros(3)) for g in m["groups"]}
    null = mobility(m["joints"], m["groups"], m["ground"], p0, m["Lsc"], m.get("belts"))
    drivers = assess.choose_drivers(m, null, p0)
    jl, jc = m["joints"][lift["di"]], m["joints"][cl["di"]]
    Sl = assess.LockedSweeper(L, A, res, m, jl, locks=[m["joints"][k] for k in drivers if k != lift["di"]])
    Sc = assess.LockedSweeper(L, A, res, m, jc, locks=[m["joints"][k] for k in drivers if k != cl["di"]])
    drum = sorted({b for d in (lift.get("payload") or {}).values() for bs in d["groups"].values() for b in bs})
    W = World(L, A, m, drum)
    D = (np.eye(3), np.zeros(3))                 # workpiece motion from its drawn pose
    poses = dict(p0)
    W.record_base(W.apply(D, W.D0), poses)
    # drawn standing on something fixed (not tilted on the mechanism)?  then flat landings put it upright
    upright_ok = "static" in W.hits(W.apply((D[0], D[1] - UP * CONTACT), W.D0), poses)
    att = None
    frames = []
    events = []

    tri_c = W.D0.mean(1)
    tri_a = np.linalg.norm(np.cross(W.D0[:, 1] - W.D0[:, 0], W.D0[:, 2] - W.D0[:, 0]), axis=1)
    com0 = (tri_c * tri_a[:, None]).sum(0) / tri_a.sum()          # thin-shell centre of mass

    def rot(axis, ang):
        k = axis / np.linalg.norm(axis)
        Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        return np.eye(3) + np.sin(ang) * Kx + (1 - np.cos(ang)) * Kx @ Kx

    def tip(D, new):
        for _ in range(3):
            Dp = W.apply(D, W.D0)
            P = W.contact_points(Dp, new)
            if len(P) == 0:
                return D, None
            com = D[0] @ com0 + D[1]
            q = P[:, [0, 2]]
            c2 = com[[0, 2]]
            # closest point of the support region (convex hull of the contacts, or a line / point)
            from scipy.spatial import ConvexHull, Delaunay
            try:
                hull = ConvexHull(q)
                if Delaunay(q[hull.vertices]).find_simplex(c2) >= 0:
                    return D, None                                   # stable
                vs = q[hull.vertices]
                segs = [(vs[i], vs[(i + 1) % len(vs)]) for i in range(len(vs))]
            except Exception:
                order = np.argsort(q @ (q[-1] - q[0] + 1e-9))
                segs = [(q[order[0]], q[order[-1]])]
            best = None
            for a2, b2 in segs:
                ab = b2 - a2
                tt = np.clip((c2 - a2) @ ab / max(ab @ ab, 1e-12), 0, 1)
                cp = a2 + tt * ab
                dd = np.linalg.norm(c2 - cp)
                if best is None or dd < best[0]:
                    best = (dd, cp, ab)
            if best[0] < 2.0:                                        # balanced on the edge: leave it
                return D, None
            cp2 = best[1]
            piv = P[np.argmin(np.linalg.norm(q - cp2, axis=1))]
            v = np.array([c2[0] - cp2[0], 0.0, c2[1] - cp2[1]])
            axis = np.cross(UP, v)
            # pick the sense that lowers the centre of mass
            sgn = 1.0
            Rt = rot(axis, np.radians(1.0))
            if (Rt @ (com - piv))[1] > (com - piv)[1]:
                sgn = -1.0

            def turned(a):
                Rr = rot(axis, sgn * np.radians(a))
                return (Rr @ D[0], Rr @ (D[1] - piv) + piv)
            lo_, hi_ = 0.0, None
            for a in (1, 2, 4, 8, 16, 32, 64, 90):
                if W.hits(W.apply(turned(a), W.D0), new):
                    hi_ = float(a)
                    break
                lo_ = float(a)
            if hi_ is None:
                D = turned(90.0)
            else:
                while hi_ - lo_ > 0.1:
                    mid = (lo_ + hi_) / 2
                    if W.hits(W.apply(turned(mid), W.D0), new):
                        hi_ = mid
                    else:
                        lo_ = mid
                if lo_ < 0.2:
                    return D, None                                   # something holds it (e.g. a clamp)
                D = turned(lo_)
            return D, f"tipped {lo_:.1f} deg"
        return D, None

    def physics(prev, new, D, att):
        Dp = W.apply(D, W.D0)
        if att is not None:
            Dn = _compose(_delta(prev[att], new[att]), D)
            moving_with = [g for g in W.G0 if np.allclose(_delta(prev[g], new[g])[1], _delta(prev[att], new[att])[1], atol=1e-6)
                           and np.allclose(_delta(prev[g], new[g])[0], _delta(prev[att], new[att])[0], atol=1e-9)]
            if W.hits(W.apply(Dn, W.D0), new, skip=moving_with):
                att = None                           # it would be driven into something: it stays there
            else:
                D = Dn
        else:
            hit = W.hits(Dp, new)
            hit = [h for h in hit if h != "static"]
            if hit:
                g = max(hit, key=lambda h: np.linalg.norm(_delta(prev[h], new[h])[1]))
                D = _compose(_delta(prev[g], new[g]), D)      # pushed / picked up
                att = g
        # gravity: it has to rest on something
        down = lambda d: (D[0], D[1] - UP * d)
        under = W.hits(W.apply(down(CONTACT), W.D0), new)
        if not under:
            lo_, hi_ = 0.0, None
            for d in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 1500):   # first landing below, near to far
                if W.hits(W.apply(down(d), W.D0), new):
                    hi_ = float(d)
                    break
                lo_ = float(d)
            if hi_ is None:
                return D, att, "nothing below"
            while hi_ - lo_ > 0.05:                                  # settle onto the contact
                mid = (lo_ + hi_) / 2
                if W.hits(W.apply(down(mid), W.D0), new):
                    hi_ = mid
                else:
                    lo_ = mid
            D = down(lo_)
            under = W.hits(W.apply(down(CONTACT), W.D0), new)
            mv = [u for u in under if u != "static"]
            att = mv[0] if mv and "static" not in under else (None if "static" in under else att)
            return D, att, (f"fell {lo_:.0f} mm" if lo_ > 8 else None)
        if att is None:
            mv = [u for u in under if u != "static"]
            if mv and "static" not in under:
                att = mv[0]                           # resting only on a moving part: it rides on it
        # tipping: the centre of mass must lie over the support; otherwise it rotates about the support edge
        D, tipped = tip(D, new)
        if tipped:
            under = W.hits(W.apply(down(CONTACT), W.D0), new)
            mv = [u for u in under if u != "static"]
            att = mv[0] if mv and "static" not in under else (None if "static" in under else att)
            return D, att, tipped
        if att is None and "static" in under and upright_ok:
            # set down tilted on a flat fixed surface it was drawn standing on: it tips back upright
            ang = np.degrees(np.arccos(np.clip((np.trace(D[0]) - 1) / 2, -1, 1)))
            if ang > 0.3:
                c0 = W.D0.reshape(-1, 3).mean(0)
                c = D[0] @ c0 + D[1]
                Du = (np.eye(3), c - c0)
                if not W.hits(W.apply(Du, W.D0), new):
                    for d in (1, 2, 4, 8, 16, 32, 64, 128):
                        if W.hits(W.apply((Du[0], Du[1] - UP * d), W.D0), new):
                            lo_, hi_ = d / 2 if d > 1 else 0.0, float(d)
                            while hi_ - lo_ > 0.05:
                                mid = (lo_ + hi_) / 2
                                if W.hits(W.apply((Du[0], Du[1] - UP * mid), W.D0), new):
                                    hi_ = mid
                                else:
                                    lo_ = mid
                            return (Du[0], Du[1] - UP * lo_), None, "set down upright"
        return D, att, None

    def drive(S, kind, frm, to, store, step):
        nonlocal poses, D, att
        n = max(1, int(np.ceil(abs(to - frm) / step)))
        for k in range(n):
            ds = (to - frm) / n
            r = S.step(poses, ds)
            if r is None:
                return False
            new = r[0]
            D, att, ev = physics(poses, new, D, att)
            if ev:
                events.append((kind, round(frm + ds * (k + 1), 1), ev))
            poses = new
            if store:
                frames.append(({int(g): (poses[g][0].tolist(), poses[g][1].tolist()) for g in poses},
                               (D[0].tolist(), D[1].tolist())))
        return True

    # settle first (the drawing may float the drum by a hair), then go to the cycle's start
    D, att, ev = physics(poses, poses, D, att)
    if ev:
        events.append(("start", 0.0, ev))
    s_l, s_c = 0.0, 0.0
    drive(Sl, "lift", s_l, pair["lift_home"], False, step_mm)
    drive(Sc, "clamp", s_c, pair["clamp_open"], False, step_mm * 2)
    events.append(("--", 0, "cycle"))
    ok = (drive(Sc, "clamp", pair["clamp_open"], pair["clamp_closed"], True, step_mm * 2) and
          drive(Sl, "lift", pair["lift_home"], pair["lift_far"], True, step_mm) and
          drive(Sl, "lift", pair["lift_far"], pair["lift_home"], True, step_mm) and
          drive(Sc, "clamp", pair["clamp_closed"], pair["clamp_open"], True, step_mm * 2))
    return dict(mech=pair["mech"], groups={int(g): [int(x) for x in W.ginst[g]] for g in W.ginst},
                drum=[int(x) for x in drum], frames=frames, events=events, ok=ok)


def build(wd, log=print):
    import analyze_layout as al
    from assess import apply_relocations
    L, res = al.load(wd)
    A, mechs, ghosts = pickle.load(open(os.path.join(wd, "assess_prep.pkl"), "rb"))
    for g in ghosts:
        L.lo[g] = np.full(3, 1e9)
        L.hi[g] = np.full(3, 1e9 + 1)
    apply_relocations(L, res, A)
    recs = pickle.load(open(os.path.join(wd, "assessment.pkl"), "rb"))
    out = []
    for pair in find_pairs(recs, mechs, A):
        log(f"work cycle: mechanism {pair['mech']}  lift {pair['lift_home']}→{pair['lift_far']}  "
            f"clamp {pair['clamp_open']}→{pair['clamp_closed']}")
        c = simulate_pair(L, A, res, mechs[pair["mech"]], pair, log)
        for e in c["events"]:
            log("   ", e)
        out.append(c)
    pickle.dump(out, open(os.path.join(wd, "cycles.pkl"), "wb"))
    return out


if __name__ == "__main__":
    build(sys.argv[1])

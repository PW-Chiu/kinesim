"""Cam pairs (higher pairs): a cam turning on its pivot pushes a follower.

The contact of a cam and its follower is a line, not a joint the contact analysis can name: as found it
is "resting", and the rules bolted the follower to the cam.  Here such contacts are taken out first and
become one constraint between the two bodies: they stay in touch along the contact normal (the follower
is held on the cam by its spring or by gravity).  The relative velocity at the contact point along the
normal is zero; contact point and normal are found again at every pose from the shapes, so the follower's
motion follows the cam profile (a ratio that changes with the angle, which a fixed-ratio joint cannot do).

Cam profile: the exact circle of an eccentric (a cylinder off the pivot axis), or a free outline: a disk
cam whose side is a free-form (B-spline) face extruded along the pivot axis.  Its profile is the whole
outline of the part cut across the axis at the contact (the contact moves from face to face as it turns),
cut finely and put back onto the exact surfaces.  Follower: a flat face, a roller (cylinder) or an edge.
"""
import numpy as np

STEP_MM = 0.1            # free outline: points this far apart, each on the exact surface

def _perp(v, d):
    return v - np.outer(v @ d, d) if v.ndim == 2 else v - (v @ d) * d


def _angle_spread(Q, d):
    """angular extent (deg) of points around an axis direction d (Q already relative to the axis)"""
    a_, b_ = _basis(d)
    ang = np.arctan2(Q @ b_, Q @ a_)
    m = np.angle(np.exp(1j * ang).mean())
    return float(np.degrees(np.abs((ang - m + np.pi) % (2 * np.pi) - np.pi).max())) * 2


def find(L, res, contacts, N, world_cyls, log=print):
    """Split the contact list: cam contacts out (returned as cam records), the rest unchanged."""
    keep, cams = [], []
    for ct in contacts:
        a, b, P, Nn, key = ct
        rec = None
        if len(key) == 2 and a < N and b < N and len(P) >= 2:
            c = res[key]
            for cam, fol, fc, ff in ((key[0], key[1], c["faces_i"], c["faces_j"]),
                                     (key[1], key[0], c["faces_j"], c["faces_i"])):
                rec = _cam_record(L, cam, fol, fc, ff, P, world_cyls)
                if rec is not None:
                    break
        if rec is None:
            keep.append(ct)
        else:
            cams.append(rec)
    if cams:
        log(f"cam pairs: {len(cams)}")
    return cams, keep


def _cam_record(L, cam, fol, fc, ff, P, world_cyls):
    rec = _circle_record(L, cam, fol, fc, P, world_cyls)
    if rec is None:
        rec = _free_record(L, cam, fol, fc, P, world_cyls)
    if rec is None:
        return None
    rec["fol_el"] = _follower(L, fol, ff, P, rec["prof"]["d"], rec.pop("centre"))
    rec["p"] = P.mean(0)
    return rec


def _circle_record(L, cam, fol, fc, P, world_cyls):
    ax = L.exact_axis(cam, fc)
    if ax is None or len(ax[2]) != 1:
        return None
    o, d, (Rc,) = ax
    d = d / np.linalg.norm(d)
    Q = _perp(P - o, d)
    rad = np.linalg.norm(Q, axis=1)
    if Rc < 1.0 or np.abs(rad - Rc).max() > 0.05 * Rc + 0.2:
        return None                                   # not the outer round face itself
    if _angle_spread(Q, d) > 20.0:
        return None                                   # wraps around it: a shaft in a bore, not a cam line
    # the cam turns about another axis, parallel to the round face and off its centre: its pivot bore or shaft
    piv = [(po, pr) for po, pd, pr in world_cyls(L, cam)
           if abs(pd @ d) > np.cos(np.radians(1)) and pr < Rc - 1.0 and np.linalg.norm(_perp(po - o, d)) > 1.0]
    if not piv:
        return None
    # the follower lies outside the round face (a pin in an eccentric hole is the other way round)
    V = L.world_tris(fol).reshape(-1, 3)
    if np.median(np.linalg.norm(_perp(V - o, d), axis=1)) <= Rc:
        return None
    return dict(cam=cam, fol=fol, prof=dict(type="circle", o=o, d=d, r=float(Rc)), centre=o)


def _follower(L, fol, ff, P, d, centre):
    """the follower's touching element: a roller, a flat face (normal towards the cam) or an edge"""
    fax = L.exact_axis(fol, ff)
    info = L.mesh[L.inst[fol][2]][2]
    R_ = L.inst[fol][3][:3, :3]
    if fax is not None and abs(fax[1] @ d) > np.cos(np.radians(1)) and len(fax[2]) == 1:
        return dict(type="circle", o=fax[0], r=float(fax[2][0]))
    if len(ff) and all(info[f]["kind"] == "plane" for f in ff):
        m = R_ @ info[ff[0]]["ez"]
        m = m / np.linalg.norm(m)
        po = P.mean(0)
        if m @ (centre - po) < 0:
            m = -m
        return dict(type="plane", o=po, n=m)
    return dict(type="circle", o=P.mean(0), r=0.0)


def _basis(d):
    a_ = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 1.0, 0])
    a_ /= np.linalg.norm(a_)
    return a_, np.cross(d, a_)


def section(L, x, o, d):
    """the outline of instance x cut by the plane through o across d: segments (k, 2, 3) in world and the
    face each segment lies on"""
    T = L.world_tris(x)
    tf = L.tri_face[L.inst[x][2]]
    s = (T - o) @ d
    try:
        import native
        nat = native.core
    except Exception:
        nat = None
    if nat is not None and hasattr(nat, "section_cut") and T.dtype == np.float64 and T.ndim == 3 \
            and s.dtype == np.float64:
        return _section_rs(nat, T, tf, s)
    return _section_loop(T, tf, s)


def _section_rs(nat, T, tf, s):
    """_section_loop in Rust (rust/ks_core/src/cams.rs)"""
    S, keep = nat.section_cut(np.ascontiguousarray(T), np.ascontiguousarray(s))
    if isinstance(tf, np.ndarray) and tf.ndim == 1 and tf.dtype.kind in "iu":
        return S, tf[keep].astype(int)
    return S, np.asarray([tf[k] for k in keep], int).reshape(-1)


def _section_loop(T, tf, s):
    segs, fid = [], []
    for k_, (tri, sv) in enumerate(zip(T, s)):
        pts = []
        for a, b in ((0, 1), (1, 2), (2, 0)):
            if (sv[a] > 0) != (sv[b] > 0):
                u = sv[a] / (sv[a] - sv[b])
                pts.append(tri[a] + u * (tri[b] - tri[a]))
        if len(pts) == 2:
            segs.append(pts)
            fid.append(tf[k_])
    return np.asarray(segs, float).reshape(-1, 2, 3), np.asarray(fid, int)


def _inside(q, S, d):
    """point q inside the closed outline S (segments), seen along d"""
    a_, b_ = _basis(d)
    A = np.c_[(S[:, 0] - q) @ a_, (S[:, 0] - q) @ b_]
    B = np.c_[(S[:, 1] - q) @ a_, (S[:, 1] - q) @ b_]
    cross = (A[:, 1] > 0) != (B[:, 1] > 0)
    x = A[cross, 0] + (0 - A[cross, 1]) * (B[cross, 0] - A[cross, 0]) / (B[cross, 1] - A[cross, 1])
    return int((x > 0).sum()) % 2 == 1


def _project(sf, P, iters=10):
    """nearest points of a B-spline surface.  Like BSplineSurf.to_uv, but a closed (periodic) direction
    wraps round instead of stopping at the seam: there to_uv left points stuck on the seam, and the
    outline had a gap a roller dropped into (3 um on a test cam)."""
    lo = np.array([sf.urange[0], sf.vrange[0]])
    hi = np.array([sf.urange[1], sf.vrange[1]])
    span = hi - lo
    per = np.array([sf.periodic_u, sf.periodic_v])

    def fix(uv):
        return np.where(per, lo + (uv - lo) % span, np.clip(uv, lo, hi))
    _, j = sf.tree.query(P)
    uv = sf.guv[j].copy()
    hu, hv = 1e-6 * span
    for _ in range(iters):
        uv = fix(uv)
        S = sf.eval(uv)
        Pu = (sf.eval(fix(uv + [hu, 0])) - sf.eval(fix(uv - [hu, 0]))) / (2 * hu)
        Pv = (sf.eval(fix(uv + [0, hv])) - sf.eval(fix(uv - [0, hv]))) / (2 * hv)
        r = P - S
        a11, a12, a22 = (Pu * Pu).sum(1), (Pu * Pv).sum(1), (Pv * Pv).sum(1)
        b1, b2 = (Pu * r).sum(1), (Pv * r).sum(1)
        det = a11 * a22 - a12 ** 2
        ok = np.abs(det) > 1e-20
        du = np.where(ok, (a22 * b1 - a12 * b2) / np.where(ok, det, 1), 0)
        dv = np.where(ok, (a11 * b2 - a12 * b1) / np.where(ok, det, 1), 0)
        uv = uv + np.stack([du, dv], 1)
    return sf.eval(fix(uv))


def _densify(L, x, S, fid):
    """cut every outline segment into STEP_MM pieces and put each point back onto its exact surface"""
    from step_mesh import BSplineSurf
    p_, n_, r_, M = L.inst[x]
    R, t = M[:3, :3], M[:3, 3]
    info = L.mesh[r_][2]
    surf = {}
    out = []
    for (A, B), f in zip(S, fid):
        n = max(1, int(np.ceil(np.linalg.norm(B - A) / STEP_MM)))
        Q = A + np.linspace(0, 1, n + 1)[:, None] * (B - A)
        fi = info[f]
        if fi["kind"] == "cylinder":
            o, ez = R @ fi["o"] + t, R @ fi["ez"]
            v = _perp(Q - o, ez)
            Q = Q - v + v / np.linalg.norm(v, axis=1, keepdims=True) * fi["r"]
        elif fi["kind"] == "bspline" and "bs" in fi:
            if f not in surf:
                b = fi["bs"]
                surf[f] = BSplineSurf(b["pu"], b["pv"], b["C"].astype(float), b["Uk"], b["Vk"], b["W"].astype(float), *b["pc"])
            ql = (Q - t) @ R                                # world -> part coordinates
            Q = _project(surf[f], ql) @ R.T + t
        out.append(np.stack([Q[:-1], Q[1:]], 1))
    return np.concatenate(out)


def _free_record(L, cam, fol, fc, P, world_cyls):
    info = L.mesh[L.inst[cam][2]][2]
    free = [f for f in fc if info[f]["kind"] == "bspline"]
    if not free or len(P) < 3:
        return None
    c0 = P.mean(0)
    T = L.world_tris(cam)
    tf = L.tri_face[L.inst[cam][2]]
    nf = []
    for f in free:
        Tf = T[tf == f]
        n_ = np.cross(Tf[:, 1] - Tf[:, 0], Tf[:, 2] - Tf[:, 0])
        nf.append(n_ / np.maximum(np.linalg.norm(n_, axis=1, keepdims=True), 1e-12))
    nf = np.vstack(nf)
    cyls = world_cyls(L, cam)
    for po, pd, pr in sorted(cyls, key=lambda c_: np.linalg.norm(_perp(c0 - c_[0], c_[1] / np.linalg.norm(c_[1])))):
        d = pd / np.linalg.norm(pd)
        # the touching free-form face is extruded along the pivot: every facet's normal lies across it
        if np.abs(nf @ d).max() > 0.1:                # (facets cut across the rows tilt a few degrees)
            continue
        rc = np.linalg.norm(_perp(c0 - po, d))
        if pr >= rc - 1.0:
            continue
        # touching along a line: a narrow band seen from the pivot, not a face wrapped around it
        if _angle_spread(_perp(P - po, d), d) > 30.0:
            continue
        segs, fid = section(L, cam, c0, d)
        if len(segs) < 8 or not _inside(po, segs, d):
            continue                                  # the pivot must lie inside the cam's outline
        # the follower lies beyond the contact, away from the pivot
        V = L.world_tris(fol).reshape(-1, 3)
        if np.median(np.linalg.norm(_perp(V - po, d), axis=1)) <= rc:
            continue
        break
    else:
        return None
    dense = _densify(L, cam, segs, fid)
    return dict(cam=cam, fol=fol, prof=dict(type="segs", d=d, segs=dense), centre=po)


def make_joint(rec, g1, g2):
    """the cam joint (kind K): g1 the cam, g2 the follower; geometry in world coordinates as drawn"""
    j = dict(g1=g1, g2=g2, kind="K", cam=rec["prof"], fol_el=rec["fol_el"], label="凸輪 cam pair",
             R1_0=np.eye(3), R2_0=np.eye(3), keys=[])
    c, e, gap = contact(j, None)
    j.update(p=c, d=e, p2=c.copy(), d2=e.copy(), gap0=gap)
    return j


def contact(j, poses):
    """contact point c, unit normal e (from the cam towards the follower) and gap, at the given poses"""
    if poses is None:
        R1, t1, R2, t2 = np.eye(3), np.zeros(3), np.eye(3), np.zeros(3)
    else:
        R1, t1 = poses[j["g1"]]
        R2, t2 = poses[j["g2"]]
    pf, fe = j["cam"], j["fol_el"]
    d = R1 @ pf["d"]
    if fe["type"] == "plane":
        o, m = R2 @ fe["o"] + t2, R2 @ fe["n"]            # m: from the follower's face towards the cam
        if pf["type"] == "circle":
            C = R1 @ pf["o"] + t1
            c = C - pf["r"] * m
            return c, -m, float(m @ (C - o) - pf["r"])
        X = pf["segs"][:, 0] @ R1.T + t1                  # the outline's points: the lowest one touches
        k = int(np.argmin((X - o) @ m))
        return X[k], -m, float((X[k] - o) @ m)
    q = R2 @ fe["o"] + t2                                 # roller centre / follower edge point
    if pf["type"] == "circle":
        C = R1 @ pf["o"] + t1
        v = _perp(q - C, d)
        dist = np.linalg.norm(v)
        e = v / dist
        return C + pf["r"] * e, e, float(dist - pf["r"] - fe["r"])
    S = pf["segs"] @ R1.T + t1                            # nearest point of the outline
    A, B = S[:, 0], S[:, 1]
    AB = B - A
    u = np.clip(np.einsum("ij,ij->i", q - A, AB) / np.maximum(np.einsum("ij,ij->i", AB, AB), 1e-12), 0, 1)
    X = A + u[:, None] * AB
    dist = np.linalg.norm(_perp(q - X, d), axis=1)
    k = int(np.argmin(dist))
    v = _perp(q - X[k], d)
    return X[k], v / np.linalg.norm(v), float(dist[k] - fe["r"])


def rows(j, poses):
    """one constraint row over [w1, v1, w2, v2]: relative velocity at the contact along its normal"""
    c, e, _ = contact(j, poses)
    cw = np.cross(c, e)
    return np.concatenate([-cw, -e, cw, e])[None, :]


def residual(j, poses):
    return np.array([contact(j, poses)[2] - j.get("gap0", 0.0)])

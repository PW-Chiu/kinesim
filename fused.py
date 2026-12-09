"""Parts drawn as one solid that have to move apart.

A cylinder whose piston rod ends inside the very part its barrel is mounted on cannot move as drawn: the
designer modelled the part the rod drives (a U-fork bar that locates the bottles) together with the frame
that carries the cylinder.  Such a part is cut in two by a plane along the stroke: the piece around the rod
end, touching nothing but the rod and workpieces, becomes a part of its own ("…（活動部分）") that the rod
carries; the rest stays where it is.

The cut is worked out once per job (splits.pkl, redone when contacts.pkl is newer) and applied to the
layout wherever the job is loaded (analysis, sweep workers, viewer export)."""
import os
import pickle
import re
import numpy as np

VERSION = 1
FASTENER = re.compile(r"螺|Screw|Nut|nut|bolt|BOLT|NUT|挡圈|擋圈|垫|墊|washer|WASHER|GB|DIN|ISO\s*\d", re.I)


# ------------------------------------------------------------------ geometry helpers
def _clip(T, n, c):
    """triangles T (k,3,3) clipped to the side n·x >= c: (triangles, source index).  An edge crossing the
    plane is cut at a point computed from its two ends in a fixed order, so neighbouring triangles get the
    very same point and stay connected."""
    s = T @ n - c
    pos = s >= 0
    npos = pos.sum(1)
    keep = npos == 3
    out, src = [T[keep]], [np.nonzero(keep)[0]]

    def cut(a, b, sa, sb):
        if tuple(a) > tuple(b):
            a, b, sa, sb = b, a, sb, sa
        return a + (b - a) * (sa / (sa - sb))
    extra, esrc = [], []
    for k in np.nonzero((npos > 0) & (npos < 3))[0]:
        t, d, p = T[k], s[k], pos[k]
        # rotate the corners so the odd one out comes first, keeping the winding
        odd = int(np.nonzero(p != (p.sum() == 2))[0][0]) if p.sum() == 2 else int(np.nonzero(p)[0][0])
        i0, i1, i2 = odd, (odd + 1) % 3, (odd + 2) % 3
        q1 = cut(t[i0], t[i1], d[i0], d[i1])
        q2 = cut(t[i0], t[i2], d[i0], d[i2])
        if p.sum() == 1:                       # only the odd corner is kept
            extra.append([t[i0], q1, q2]); esrc.append(k)
        else:                                  # the odd corner is cut away: a quad, two triangles
            extra.append([q1, t[i1], t[i2]]); esrc.append(k)
            extra.append([q1, t[i2], q2]); esrc.append(k)
    if extra:
        out.append(np.array(extra)); src.append(np.array(esrc))
    return np.concatenate(out), np.concatenate(src)


def _components(T):
    """connected pieces of a triangle soup (triangles sharing a corner point)"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if not len(T):
        return np.zeros(0, int)
    V = np.round(T.reshape(-1, 3), 4)
    _, inv = np.unique(V, axis=0, return_inverse=True)
    inv = inv.reshape(-1, 3)
    nv = inv.max() + 1
    k = len(T)
    r = np.r_[inv[:, 0], inv[:, 1], inv[:, 2]]
    c = np.r_[np.arange(k), np.arange(k), np.arange(k)] + nv
    _, lab = connected_components(coo_matrix((np.ones(len(r)), (r, c)), shape=(nv + k, nv + k)), directed=False)
    return lab[nv:]


def _pt_tri_dist(P, T):
    """distance of each point of P to the nearest triangle of T (exact, chunked)"""
    if not len(P) or not len(T):
        return np.full(len(P), np.inf)
    lo, hi = T.min(1), T.max(1)
    out = np.full(len(P), np.inf)
    for s0 in range(0, len(P), 64):
        Q = P[s0:s0 + 64]
        for qi, q in enumerate(Q):
            m = np.all((lo <= q + 2.0) & (hi >= q - 2.0), 1)
            if not m.any():
                continue
            A, B, C = T[m, 0], T[m, 1], T[m, 2]
            out[s0 + qi] = float(np.sqrt(_sqdist(q, A, B, C).min()))
    return out


def _sqdist(p, A, B, C):
    """squared distance of point p to triangles (A, B, C) (Ericson, closest point on triangle)"""
    ab, ac, ap = B - A, C - A, p - A
    d1, d2 = np.einsum("ij,ij->i", ab, ap), np.einsum("ij,ij->i", ac, ap)
    bp = p - B
    d3, d4 = np.einsum("ij,ij->i", ab, bp), np.einsum("ij,ij->i", ac, bp)
    cp = p - C
    d5, d6 = np.einsum("ij,ij->i", ab, cp), np.einsum("ij,ij->i", ac, cp)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    den = np.where(np.abs(va + vb + vc) < 1e-18, 1e-18, va + vb + vc)
    v, w = vb / den, vc / den
    X = A + ab * v[:, None] + ac * w[:, None]                         # inside the face
    # edges and corners
    with np.errstate(divide="ignore", invalid="ignore"):
        tab = np.clip(np.nan_to_num(d1 / (d1 - d3)), 0, 1)
        tac = np.clip(np.nan_to_num(d2 / (d2 - d6)), 0, 1)
        tbc = np.clip(np.nan_to_num((d4 - d3) / ((d4 - d3) + (d5 - d6))), 0, 1)
    E1 = A + ab * tab[:, None]
    E2 = A + ac * tac[:, None]
    E3 = B + (C - B) * tbc[:, None]
    inside = (va >= 0) & (vb >= 0) & (vc >= 0)
    dd = np.stack([((E - p) ** 2).sum(1) for E in (E1, E2, E3)], 1).min(1)
    return np.where(inside, ((X - p) ** 2).sum(1), dd)


# ------------------------------------------------------------------ detection
def _rod_tip(L, rod, barrel):
    """axis point and direction (out of the barrel) of the rod's free end, and the rod's radius there"""
    V = L.world_tris(rod).reshape(-1, 3)
    c = V.mean(0)
    w, U = np.linalg.eigh(np.cov((V - c).T))
    d = U[:, 2]
    Vb = L.world_tris(barrel).reshape(-1, 3)
    if (Vb.mean(0) - c) @ d > 0:
        d = -d
    a = (V - c) @ d
    tipa = a.max()
    ring = V[a > tipa - 3.0]
    o = c + d * ((ring - c) @ d).mean()
    rad = (ring - o) - np.outer((ring - o) @ d, d)
    r_tip = float(np.linalg.norm(rad, axis=1).max())
    # the axis through the centre of the end ring
    o = ring.mean(0) - d * (((ring.mean(0) - c) @ d) - tipa)
    return o, d, r_tip


def _blocked(L, part, o, d, r_tip):
    """source triangles of `part` that sit on the rod axis right at the rod end (the rod screwed into it
    or butting against it): material inside 0.7 of the rod radius, from 3 mm behind to 4 mm ahead"""
    T = L.world_tris(part)
    rng = np.random.default_rng(7)
    w = rng.dirichlet([1, 1, 1], size=(len(T), 24))
    P = np.einsum("tkj,tjd->tkd", w, T)
    P = np.concatenate([P, T], 1)
    q = P - o
    ax = q @ d
    rr = np.linalg.norm(q - ax[..., None] * d, axis=-1)
    hit = (rr < max(0.7 * r_tip, 1.0)) & (ax > -3.0) & (ax < 4.0)
    return np.nonzero(hit.any(1))[0]


def _contact_points(res, part, skip):
    """contact sample points on `part` from every contact with a part not in skip"""
    out = []
    for (a, b), c in res.items():
        if part not in (a, b):
            continue
        other = b if a == part else a
        if other in skip:
            continue
        P = c.get("P") if a == part else c.get("Pb")
        if P is not None and len(P):
            out.append((other, np.asarray(P, float)))
    return out


def _best_cut(L, res, part, rod, seeds, d, skip, log):
    """the plane along the stroke that frees the largest piece around the rod end touching nothing but the
    rod and workpieces"""
    p_, n_, r_, M = L.inst[part]
    R, t = M[:3, :3], M[:3, 3]
    info = L.mesh[r_][2]
    T = L.world_tris(part)
    area = 0.5 * np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
    cands = set()
    for f in info:
        if f["kind"] != "plane":
            continue
        n = R @ np.asarray(f["ez"], float)
        if 0.02 < abs(n @ d) < 0.98:          # along the stroke (a slide face) or square to it (where it leaves its guide)
            continue
        n = n / np.linalg.norm(n)
        k = int(np.argmax(np.abs(n)))
        if n[k] < 0:
            n = -n
        lev = float(n @ (R @ np.asarray(f["o"], float) + t))
        cands.add((tuple(np.round(n, 4)), round(lev, 2)))
    others = _contact_points(res, part, skip)
    best = None
    seeds = set(int(s) for s in seeds)
    for nt, lev in sorted(cands):
        n = np.array(nt)
        for sgn in (1.0, -1.0):
            Tc, src = _clip(T, sgn * n, sgn * lev)
            if not len(Tc):
                continue
            lab = _components(Tc)
            hit = [lab[k] for k in range(len(Tc)) if src[k] in seeds]
            if not hit:
                continue
            comp = max(set(hit), key=hit.count)
            Tp = Tc[lab == comp]
            ap = 0.5 * np.linalg.norm(np.cross(Tp[:, 1] - Tp[:, 0], Tp[:, 2] - Tp[:, 0]), axis=1).sum()
            if ap > 0.7 * area.sum() or ap < 0.01 * area.sum():
                continue
            if best is not None and ap <= best[0]:
                continue
            ok = True
            for other, P in others:
                Pin = P[(P @ (sgn * n)) >= sgn * lev - 0.05]
                if len(Pin) and (_pt_tri_dist(Pin, Tp) < 0.3).mean() > 0.05:
                    ok = False
                    break
            if ok:
                best = (ap, sgn * n, sgn * lev)
            if os.environ.get("KINESIM_FUSED_DEBUG"):
                log(f"   cut {np.round(sgn * n, 2)} @ {sgn * lev:.1f}: piece {ap / area.sum():.2f} of the area, ok={ok}"
                    + ("" if ok else f" (touches {other})"))
    return best


def detect(L, res, log=print):
    from analyze_layout import CYL_ROD, WORKPIECE
    import cylinders
    N = len(L.inst)
    names = L.names
    nb = {}
    for a, b in res:
        if a < N and b < N:
            nb.setdefault(a, set()).add(b)
            nb.setdefault(b, set()).add(a)
    wp = {i for i in range(N) if WORKPIECE.search(names[i])}
    out, used = [], set()
    for rod in range(N):
        if not CYL_ROD.search(names[rod]):
            continue
        bars = [b for b in nb.get(rod, ()) if cylinders.named(names[b]) and not CYL_ROD.search(names[b])]
        if len(bars) != 1:
            continue
        barrel = bars[0]
        o, d, r_tip = _rod_tip(L, rod, barrel)
        mounts = [m for m in nb.get(barrel, ()) if m != rod and m not in wp and not FASTENER.search(names[m])
                  and not cylinders.named(names[m]) and m not in used]
        for m in mounts:
            seeds = _blocked(L, m, o, d, r_tip)
            if not len(seeds):
                continue
            skip = {rod} | wp
            cut = _best_cut(L, res, m, rod, seeds, d, skip, log)
            if cut is None:
                log(f"rod {names[rod][:30]} ends in {names[m][:30]}, the part its barrel is mounted on; no cut frees it")
                continue
            out.append(dict(part=m, rod=rod, barrel=barrel, n=cut[1], c=cut[2], seeds=[int(x) for x in seeds]))
            used.add(m)
            log(f"rod {names[rod][:30]} ends in {names[m][:30]} (its own mount): split along the stroke")
            break
    return out


# ------------------------------------------------------------------ applying a cut
def _mesh_of(T, fid, info, mname):
    """(V, F, faceinfo, name) from triangles grouped by their CAD face"""
    order = np.argsort(fid, kind="stable")
    T, fid = T[order], fid[order]
    V, inv = np.unique(np.round(T.reshape(-1, 3), 6), axis=0, return_inverse=True)
    F = inv.reshape(-1, 3).astype(np.int32)
    cnt = np.bincount(fid, minlength=len(info))
    return (V.astype(np.float64), F, [dict(f, ntri=int(cnt[k])) for k, f in enumerate(info)], mname)


def _guides(info, Tn, fn, Tpiece, nl, cl):
    """faces behind the cut that belong to guide rods of the piece: a cylinder along the stroke starting at
    the cut where the piece is, every further cylinder on the same axis no thicker than it (the rod's far
    end beyond its bushing) and the flat ends of those"""
    P = np.round(Tpiece.reshape(-1, 3), 3)
    pset = {tuple(x) for x in P[np.abs(P @ nl - cl) < 0.02]}
    axes = []
    for k, f in enumerate(info):
        if f["kind"] != "cylinder" or abs(abs(np.asarray(f["ez"]) @ nl) - 1) > 1e-3:
            continue
        Q = Tn[fn == k].reshape(-1, 3)
        if not len(Q) or abs((Q @ nl).max() - cl) > 0.02:
            continue
        if any(tuple(x) in pset for x in np.round(Q, 3)):
            axes.append((np.asarray(f["o"], float), float(f["r"])))
    out = set()
    for o0, r0 in axes:
        for k, f in enumerate(info):
            Q = Tn[fn == k].reshape(-1, 3)
            if not len(Q):
                continue
            q = Q - o0
            rad = np.linalg.norm(q - np.outer(q @ nl, nl), axis=1)
            if f["kind"] == "cylinder" and abs(abs(np.asarray(f["ez"]) @ nl) - 1) < 1e-3 and f["r"] <= r0 + 0.01                     and rad.max() <= r0 + 0.05:
                out.add(k)
            elif f["kind"] == "plane" and abs(abs(np.asarray(f["ez"]) @ nl) - 1) < 1e-3 and rad.max() <= r0 + 0.05:
                out.add(k)
    return out


def build(L, rec):
    """the two meshes of a cut (in the part's own frame), stored in the record"""
    part, n, c = rec["part"], np.asarray(rec["n"]), float(rec["c"])
    p_, nm, r_, M = L.inst[part]
    V0, F0, info, mname = L.mesh[r_]
    R, t = M[:3, :3], M[:3, 3]
    nl, cl = R.T @ n, c - n @ t
    Tl = V0[F0]
    face = L.tri_face[r_]
    Tp, sp = _clip(Tl, nl, cl)
    Tn, sn = _clip(Tl, -nl, -cl)
    lab = _components(Tp)
    seeds = set(int(s) for s in rec["seeds"])
    hit = [lab[k] for k in range(len(Tp)) if sp[k] in seeds]
    inp = lab == max(set(hit), key=hit.count)
    fn = face[sn]
    g = _guides(info, Tn, fn, Tp[inp], nl, cl)
    ing = np.isin(fn, list(g)) if g else np.zeros(len(Tn), bool)
    rec["guides"] = sorted(int(x) for x in g)
    rec["moving"] = _mesh_of(np.concatenate([Tp[inp], Tn[ing]]), np.concatenate([face[sp[inp]], fn[ing]]), info, mname)
    rec["fixed"] = _mesh_of(np.concatenate([Tn[~ing], Tp[~inp]]), np.concatenate([fn[~ing], face[sp[~inp]]]), info, mname)
    return rec


def _apply_geometry(L, recs):
    from layout import Layout
    for k, rec in enumerate(recs):
        part = rec["part"]
        p_, nm, r_, M = L.inst[part]
        rf, rm = -(2 * part + 1), -(2 * part + 2)          # new mesh ids: never one of the file's own (>= 0)
        L.mesh[rf], L.mesh[rm] = rec["fixed"], rec["moving"]
        for rr in (rf, rm):
            L.tri_face[rr] = np.repeat(np.arange(len(L.mesh[rr][2])), [f["ntri"] for f in L.mesh[rr][2]])
        L.inst[part] = (p_, nm, rf, M)
        L.inst.append((p_ + "#moving", nm + "（活動部分）", rm, M))
        L.names = [x[1] for x in L.inst]
        rec["new"] = len(L.inst) - 1
    lo, hi = [], []
    for p_, n_, r_, M in L.inst:
        V = L.mesh[r_][0] @ M[:3, :3].T + M[:3, 3]
        lo.append(V.min(0))
        hi.append(V.max(0))
    L.lo, L.hi = np.array(lo), np.array(hi)
    L.__dict__.pop("_tcache", None)
    L.__dict__.pop("_tcache_n", None)
    L.split_attach = [(rec["rod"], rec["new"]) for rec in recs]
    L.split_parts = {rec["new"]: rec["part"] for rec in recs}


def _contacts(L, recs):
    from kinesim import screw_dof
    out = {}
    touched = {r["part"] for r in recs} | {r["new"] for r in recs}
    for i, j in L.candidate_pairs():
        if i not in touched and j not in touched:
            continue
        c = L.pair_contact(i, j)
        if c is None:
            continue
        P = np.vstack([c["P"], c["Pb"]])
        Nn = np.vstack([c["N"], -c["Nb"]])
        try:
            c["type"], c["prims"], _ = screw_dof(P, Nn)
        except Exception:
            continue
        for f in ("P", "N", "Pb", "Nb"):
            c[f] = np.asarray(c[f], np.float32)
        out[(i, j)] = c
    return out


def apply(wd, L, res=None, log=print):
    """cut the fused parts of this job (worked out once, cached in splits.pkl) into L, and their contacts
    into res"""
    if os.environ.get("KINESIM_NO_FUSED"):
        return []
    path = os.path.join(wd, "splits.pkl")
    cpath = os.path.join(wd, "contacts.pkl")
    data = None
    if os.path.exists(path):
        try:
            data = pickle.load(open(path, "rb"))
            if data.get("version") != VERSION or (os.path.exists(cpath) and os.path.getmtime(cpath) > os.path.getmtime(path)) \
                    or data.get("n_inst") != len(L.inst):
                data = None
        except Exception:
            data = None
    if data is None:
        if res is None:
            return []
        try:
            recs = detect(L, res, log)
        except Exception as e:                      # never let this stop an analysis
            log(f"fused-part check skipped: {e}")
            recs = []
        n0 = len(L.inst)
        for rec in recs:
            build(L, rec)
        contacts = {}
        if recs:
            _apply_geometry(L, recs)
            contacts = _contacts(L, recs)
        data = {"version": VERSION, "n_inst": n0, "recs": recs, "contacts": contacts}
        try:
            pickle.dump(data, open(path, "wb"))
        except OSError:
            pass
        if not recs:
            return []
    else:
        recs = data["recs"]
        if not recs:
            return []
        _apply_geometry(L, recs)
    if res is not None:
        parts = {r["part"] for r in recs}
        for k in [k for k in res if k[0] in parts or k[1] in parts]:
            del res[k]
        res.update(data["contacts"])
    return recs

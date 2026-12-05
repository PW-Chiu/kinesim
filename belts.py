"""Belt drives: a timing belt couples the motion of the bodies it runs over.

The belt is not simulated as a flexible body.  Its path is read once from the model (the belt as drawn) and
turned into velocity constraints:

  * every straight span of the belt is inextensible: the material at both ends of the span moves at the same
    speed along the span.  The material at a tangent point moves with the surface of the pulley it touches
    (no slip), at a clamp with the body it is clamped to.
  * an idler that is not modelled as turning (bearings drawn as one solid with the frame) lets the belt run
    over it freely: the spans on both sides of it are joined into one constraint.

Only the turning pulleys and the clamps are "coupled" ends, so a CoreXY gantry, a belt-driven carriage, a
pulley-to-pulley transmission and a conveyor belt all come out of the same rule.  The constraint rows are
linear in the body twists and are added to the joint rows wherever the mechanism's mobility is solved.

A chain is a list of spans; a span is (start_end, finish_end); an end is (group, c, o) with the world point
P = R c + t + o for the group's pose (R, t): c is a point on the axis of a turning pulley (o the offset of the
tangent point from it, kept fixed in the world while the pulley turns) or the attachment point itself (o = 0).
"""
import re
import collections
import numpy as np

BELT = re.compile(r"belt(?!.*(?:lock|clamp|holder|tension|grip|anchor|guard|cover|bracket|mount|tooth|teeth))|皮帶|皮带|同步带|同步帶|timing\s*belt", re.I)


def _plane(P):
    c = P.mean(0)
    _, s, Vt = np.linalg.svd(P - c, full_matrices=False)
    return c, Vt[0], Vt[1], Vt[2], s


def _circle(Q):
    """least-squares circle through 2D points -> centre, radius, rms"""
    A = np.c_[2 * Q, np.ones(len(Q))]
    b = (Q ** 2).sum(1)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    c = x[:2]
    r = float(np.sqrt(max(x[2] + c @ c, 0.0)))
    rms = float(np.sqrt(np.mean((np.linalg.norm(Q - c, axis=1) - r) ** 2)))
    return c, r, rms


def _path(Q2, cell=0.5, link=1.3):
    """order the belt's points along its length: returns (nodes 2D, t along the belt, closed?)"""
    from scipy.spatial import cKDTree
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra, connected_components
    k = np.unique(np.floor(Q2 / cell).astype(np.int64), axis=0)
    X = (k + 0.5) * cell
    tr = cKDTree(X)
    pr = tr.query_pairs(link, output_type="ndarray")
    if len(pr) == 0:
        return None
    w = np.linalg.norm(X[pr[:, 0]] - X[pr[:, 1]], axis=1)
    n = len(X)
    G = coo_matrix((np.r_[w, w], (np.r_[pr[:, 0], pr[:, 1]], np.r_[pr[:, 1], pr[:, 0]])), shape=(n, n)).tocsr()
    nc, lab = connected_components(G, directed=False)
    if nc > 1:                                   # keep the biggest piece (teeth may leave crumbs)
        big = np.bincount(lab).argmax()
        keep = np.nonzero(lab == big)[0]
        X = X[keep]
        G = G[keep][:, keep]
        n = len(X)
    d0 = dijkstra(G, indices=0)
    e1 = int(np.argmax(np.where(np.isfinite(d0), d0, -1)))
    t = dijkstra(G, indices=e1)
    T = float(t[np.isfinite(t)].max())
    # closed loop: half way round, the points fall in two separate cross-sections
    mid = np.nonzero(np.abs(t - T / 2) < 2.0)[0]
    closed = False
    if len(mid) > 2:
        tm = cKDTree(X[mid])
        pm = tm.query_pairs(3.0, output_type="ndarray")
        H = coo_matrix((np.ones(len(pm)), (pm[:, 0], pm[:, 1])), shape=(len(mid), len(mid)))
        ncm, labm = connected_components(H, directed=False)
        closed = ncm >= 2 and np.bincount(labm).min() > 2
    if closed:
        b_ = mid[labm == 0][0]
        c_ = mid[labm == 1][0]
        db, dc = dijkstra(G, indices=b_), dijkstra(G, indices=c_)
        L_ = 2 * T
        t = np.where(db <= dc, t, L_ - t)        # branch 2 runs back from the far end
        return X, t, True, L_
    return X, t, False, T


def detect(L, A, joints, log=print):
    """belt couplings for the analysed layout: list of dict(belt=part, chains=[...], groups=set)"""
    from scipy.spatial import cKDTree
    N = A["N"]
    groups = A["groups"]
    gid = {x: g for g, xs in groups.items() for x in xs}
    out = []
    touch = collections.defaultdict(set)
    for (i, k) in A["res_keys"]:
        touch[i].add(k)
        touch[k].add(i)
    for b in range(N):
        if not BELT.search(str(L.names[b])):
            continue
        T = L.world_tris(b)
        if len(T) < 20:
            continue
        rng = np.random.default_rng(0)
        # the corners alone leave long straight spans empty (one long triangle from pulley to pulley):
        # fill every triangle with points about 0.5 mm apart
        area = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2
        k = np.minimum(np.ceil(area / 0.25).astype(int), 4000)
        k = np.maximum((k * min(1.0, 250000.0 / max(k.sum(), 1))).astype(int), 0)
        idx = np.repeat(np.arange(len(T)), k)
        s_ = np.sqrt(rng.random(len(idx)))
        r2 = rng.random(len(idx))
        w = np.stack([1 - s_, s_ * (1 - r2), s_ * r2], 1)
        P = np.vstack([T.reshape(-1, 3), np.einsum("ij,ijk->ik", w, T[idx])])
        if len(P) > 300000:
            P = P[rng.choice(len(P), 300000, replace=False)]
        o, e1, e2, nrm, s = _plane(P)
        if s[2] > 0.2 * s[1]:
            continue                             # not a flat loop (a belt drawn twisted): leave it alone
        Q2 = np.c_[(P - o) @ e1, (P - o) @ e2]
        pt = _path(Q2)
        if pt is None:
            continue
        X, t, closed, Ltot = pt
        tree2 = cKDTree(X)
        to3 = lambda q: o + q[0] * e1 + q[1] * e2
        tree3 = cKDTree(P)
        # where the belt touches other parts: points of the belt within 1.2 mm of them
        junc = []
        for k in touch[b]:
            if k >= N or gid.get(k) is None or BELT.search(str(L.names[k])):
                continue                          # (another belt drawn over this one holds nothing)
            V = L.world_tris(k)
            V = np.vstack([V.reshape(-1, 3), V.mean(1)])
            d, _ = tree3.query(V, distance_upper_bound=1.2)
            near = V[np.isfinite(d)]
            if len(near) < 3:
                continue
            q = np.c_[(near - o) @ e1, (near - o) @ e2]
            _, ni = tree2.query(q)
            tq = t[ni]
            ok = np.isfinite(tq)
            q, tq = q[ok], tq[ok]
            if len(q) < 3:
                continue
            od = np.argsort(tq)
            q, tq = q[od], tq[od]
            cut = np.nonzero(np.diff(tq) > 15.0)[0]          # one part can hold the belt in two places
            for seg in np.split(np.arange(len(tq)), cut + 1):
                if len(seg) >= 3:
                    junc.append(dict(part=k, g=gid[k], q=q[seg], t0=float(tq[seg][0]), t1=float(tq[seg][-1])))
        if len(junc) < 2:
            continue
        # one junction per body and place (two stacked bearings of an idler, two clamp screws)
        junc.sort(key=lambda j: j["t0"])
        merged = []
        for j in junc:
            m = next((m for m in merged if m["g"] == j["g"] and j["t0"] <= m["t1"] + 8.0 and j["t1"] >= m["t0"] - 8.0), None)
            if m is None:
                merged.append(dict(j, parts=[j["part"]]))
            else:
                m["q"] = np.vstack([m["q"], j["q"]])
                m["t0"], m["t1"] = min(m["t0"], j["t0"]), max(m["t1"], j["t1"])
                m["parts"].append(j["part"])
        merged.sort(key=lambda j: (j["t0"] + j["t1"]) / 2)
        # two bodies holding the belt at the same place (a toothed and a smooth idler stacked on one pin):
        # the belt runs over them as one; keep the one it touches most
        one = []
        for j in merged:
            if one and j["t0"] < one[-1]["t1"] - 2.0:
                if len(j["q"]) > len(one[-1]["q"]):
                    one[-1] = j
                continue
            one.append(j)
        merged = one

        def pt_at(tt):
            sel = np.abs(t - tt) < 1.0
            if not sel.any():
                sel = np.argsort(np.abs(t - tt))[:5]
            return to3(X[sel].mean(0))
        for j in merged:
            c2, r, rms = _circle(j["q"])
            ang = np.unwrap(np.arctan2(j["q"][:, 1] - c2[1], j["q"][:, 0] - c2[0]))
            span = float(np.ptp(ang)) if len(ang) else 0.0
            j["round"] = 2.0 <= r <= 80.0 and rms < 0.15 * r and span > np.radians(20)
            j["c3"] = to3(c2) if j["round"] else None
            j["r"] = r
            j["spin"] = False
            if j["round"]:
                for jj in joints:
                    if jj["kind"] in ("R", "C") and j["g"] in (jj["g1"], jj["g2"]) and abs(jj["d"] @ nrm) > 0.98:
                        p_ = np.asarray(jj["p"], float)
                        off = (j["c3"] - p_) - ((j["c3"] - p_) @ jj["d"]) * jj["d"]
                        if np.linalg.norm(off) < max(1.0, 0.3 * r):
                            j["spin"] = True
                            break
            j["kind"] = "pulley" if j["spin"] else ("idler" if j["round"] else "clamp")
            j["Pin"], j["Pout"] = pt_at(j["t0"]), pt_at(j["t1"])
            j["mid"] = pt_at((j["t0"] + j["t1"]) / 2)

        def tan_at(tt):
            sel = np.abs(t - tt) < 4.0
            Y = X[sel]
            if len(Y) < 3:
                return None
            c_ = Y.mean(0)
            d_ = np.linalg.svd(Y - c_)[2][0]
            if np.cov(np.c_[(Y - c_) @ d_, t[sel]].T)[0, 1] < 0:
                d_ = -d_
            return d_[0] * e1 + d_[1] * e2

        def end(j, P_):
            if j["kind"] == "pulley":
                return (j["g"], j["c3"].copy(), P_ - j["c3"])
            return (j["g"], P_.copy(), np.zeros(3))
        coupled = [k for k, j in enumerate(merged) if j["kind"] != "idler"]
        chains = []
        if len(coupled) >= 2 or (closed and len(coupled) >= 1):
            pairs = list(zip(coupled[:-1], coupled[1:]))
            if closed:
                pairs.append((coupled[-1], coupled[0] + len(merged)))
            for a_, z_ in pairs:
                seq = [merged[k % len(merged)] for k in range(a_, z_ + 1)]
                spans = []
                for u_, v_ in zip(seq[:-1], seq[1:]):
                    # a span too short to give its direction (belt going straight from a pulley onto the
                    # next idler) takes the belt's own direction there
                    u0 = tan_at((u_["t1"] + v_["t0"]) / 2) if np.linalg.norm(v_["Pin"] - u_["Pout"]) < 4.0 else None
                    spans.append((end(u_, u_["Pout"]), end(v_, v_["Pin"]), u0))
                if spans and len({e[0] for s_ in spans for e in s_[:2]}) > 1:
                    chains.append(spans)
        if not chains:
            continue
        gs = {e[0] for ch in chains for s_ in ch for e in s_[:2]}
        kinds = collections.Counter(j["kind"] for j in merged)
        log(f"belt drive: {L.names[b]}  length {Ltot:.0f} mm, {'closed loop' if closed else 'open (clamped ends)'}, "
            f"pulleys {kinds['pulley']}, idlers {kinds['idler']}, clamps {kinds['clamp']}, {len(chains)} constraints")
        hgt = P @ nrm
        out.append(dict(belt=b, chains=chains, groups=gs, closed=closed, length=Ltot, normal=nrm.tolist(),
                        width=float(np.ptp(hgt)), mid_h=float((hgt.max() + hgt.min()) / 2),
                        path=[dict(kind=j["kind"], g=int(j["g"]), c=(j["c3"].tolist() if j["c3"] is not None else None),
                                   r=float(j["r"]), Pin=j["Pin"].tolist(), Pout=j["Pout"].tolist(), mid=j["mid"].tolist())
                              for j in merged],
                        junctions=[(j["kind"], j["g"], j["parts"], round(j["r"], 1), round(j["t0"]), round(j["t1"]),
                                   j["Pin"].round(1).tolist(), j["Pout"].round(1).tolist()) for j in merged]))
    return out


def _P(end, poses):
    g, c, o = end
    R, t = poses[g]
    return R @ c + t + o


def rows(chains, idx, poses):
    """constraint rows over the 6*len(idx) twist unknowns [w, v] (v = velocity at the world origin)"""
    out = []
    n = len(idx)
    for ch in chains:
        r = np.zeros(6 * n)
        ok = True
        for s_, e_, u0 in ch:
            if s_[0] not in idx or e_[0] not in idx:
                ok = False
                break
            Ps, Pe = _P(s_, poses), _P(e_, poses)
            u = Pe - Ps
            lu = np.linalg.norm(u)
            if u0 is not None and lu < 4.0:
                u = np.asarray(u0, float)
            elif lu < 1e-6:
                continue
            else:
                u = u / lu
            for (g, P_), sg in (((s_[0], Ps), -1.0), ((e_[0], Pe), 1.0)):
                k = idx[g]
                r[6 * k:6 * k + 3] += sg * np.cross(P_, u)
                r[6 * k + 3:6 * k + 6] += sg * u
        if ok and np.abs(r).max() > 1e-9:
            out.append(r)
    return out


def point_rows(chains, idx, poses):
    """rows giving the velocity (3 components) of every end point of the belt spans"""
    out = []
    n = len(idx)
    I = np.eye(3)
    for ch in chains:
        for sp in ch:
            for end in sp[:2]:
                if end[0] not in idx:
                    continue
                P_ = _P(end, poses)
                k = idx[end[0]]
                for a in range(3):
                    r = np.zeros(6 * n)
                    r[6 * k:6 * k + 3] = np.cross(P_, I[a])
                    r[6 * k + 3:6 * k + 6] = I[a]
                    out.append(r)
    return np.array(out) if out else np.zeros((0, 6 * n))


def view_data(A):
    """belt paths for the viewer: each junction with a part of its body (so the viewer can find where that
    body is drawn at any moment) and the points the belt runs through"""
    out = []
    N = A["N"]
    for bd in A.get("belt_drives", []):
        path = []
        for j in bd.get("path", []):
            xs = [int(x) for x in A["groups"].get(j["g"], []) if x < N]
            if not xs:
                break
            path.append(dict(j, part=min(xs)))
        else:
            out.append(dict(belt=int(bd["belt"]), closed=bool(bd["closed"]), normal=bd["normal"],
                            width=bd["width"], path=path))
    return out

#!/usr/bin/env python3
"""KineSim prototype - automatic joint inference + motion sweep + interference check.

Input : one STL per part, all in assembly coordinates.
Idea  : 1) find contact patches between every pair of parts (facing surfaces within tol)
        2) every contact point p with normal n forbids relative twists (w, v) with
           n . (v + w x p) != 0   ->  the null-space of all those rows = motions that keep
           the parts sliding on each other (screw theory). Its dimension = DOF, its basis
           tells revolute / prismatic / cylindrical / planar ...
        3) build the part graph, pick the ground, sweep every joint, run exact
           triangle-triangle collision against everything else, bisect the limit.
Only numpy + scipy.
"""
import argparse
import json
import os
import numpy as np
from scipy.spatial import cKDTree
from meshlib import read_stl

# ------------------------------------------------------------------ geometry helpers

def tri_normals_areas(T):
    c = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    a = np.linalg.norm(c, axis=1)
    return c / np.maximum(a, 1e-15)[:, None], a / 2


def sample_surface(T, h, rng):
    n, a = tri_normals_areas(T)
    k = np.maximum(1, np.ceil(a / (h * h))).astype(int)
    idx = np.repeat(np.arange(len(T)), k)
    s = np.sqrt(rng.random(len(idx)))
    r2 = rng.random(len(idx))
    w = np.stack([1 - s, s * (1 - r2), s * r2], 1)
    P = np.einsum("ij,ijk->ik", w, T[idx])
    return P, n[idx], idx


def rodrigues(axis, ang):
    k = axis / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def seg_tri(P0, P1, T, eps=1e-9):
    d = P1 - P0
    e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    p = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-14
    inv = np.where(ok, 1.0 / np.where(ok, det, 1), 0)
    s = P0 - T[:, 0]
    u = np.einsum("ij,ij->i", s, p) * inv
    q = np.cross(s, e1)
    v = np.einsum("ij,ij->i", d, q) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    return ok & (u >= -eps) & (v >= -eps) & (u + v <= 1 + eps) & (t >= 0) & (t <= 1)


def tri_tri(A, B):
    """Vectorised non-coplanar triangle-triangle intersection (edge piercing test)."""
    try:
        import native
        nat = native.core
    except Exception:
        nat = None
    if nat is not None and isinstance(A, np.ndarray) and isinstance(B, np.ndarray) and A.dtype == np.float64 \
            and B.dtype == np.float64 and A.ndim == 3:
        return nat.tri_tri(np.ascontiguousarray(A), np.ascontiguousarray(B))
    hit = np.zeros(len(A), bool)
    for X, Y in ((A, B), (B, A)):
        for a, b in ((0, 1), (1, 2), (2, 0)):
            hit |= seg_tri(X[:, a], X[:, b], Y)
    return hit


def collide(Tm, Ts, chunk=400):
    """Return (moving_tri_idx, static_tri_idx) of intersecting pairs."""
    mnm, mxm, mns, mxs = Tm.min(1), Tm.max(1), Ts.min(1), Ts.max(1)
    sel_s = np.nonzero(np.all((mns <= mxm.max(0)) & (mxs >= mnm.min(0)), 1))[0]
    if len(sel_s) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    sel_m = np.nonzero(np.all((mnm <= mxs[sel_s].max(0)) & (mxm >= mns[sel_s].min(0)), 1))[0]
    out_i, out_j = [], []
    for k in range(0, len(sel_m), chunk):
        im = sel_m[k:k + chunk]
        ov = np.all((mnm[im][:, None] <= mxs[sel_s][None]) & (mxm[im][:, None] >= mns[sel_s][None]), 2)
        i, j = np.nonzero(ov)
        if len(i) == 0:
            continue
        h = tri_tri(Tm[im[i]], Ts[sel_s[j]])
        out_i.append(im[i[h]])
        out_j.append(sel_s[j[h]])
    if not out_i:
        return np.zeros(0, int), np.zeros(0, int)
    return np.concatenate(out_i), np.concatenate(out_j)

# ------------------------------------------------------------------ contact + DOF

def contact_mask(PA, NA, treeB, PB, NB, IB, TB, tol, rad):
    """Point of A is in contact if it faces a triangle of B and projects inside it within tol."""
    # same tests as evaluating all (point, neighbour) pairs at once, but the cheap ones go first and the
    # projection is only computed for the candidates that survive them (most fail on range or normals)
    out = np.zeros(len(PA), bool)
    d, j = treeB.query(PA, k=12, distance_upper_bound=rad)
    ii, kk = np.nonzero(np.isfinite(d))
    if len(ii) == 0:
        return out
    jj = j[ii, kk]
    nb = NB[jj]
    opp = np.einsum("ik,ik->i", NA[ii], nb) < -0.95
    ii, jj, nb = ii[opp], jj[opp], nb[opp]
    if len(ii) == 0:
        return out
    tri = TB[IB[jj]]                                           # (n,3,3)
    diff = PA[ii] - tri[:, 0]
    plane = np.einsum("ik,ik->i", diff, nb)
    near = np.abs(plane) < tol
    ii, nb, tri, diff, plane = ii[near], nb[near], tri[near], diff[near], plane[near]
    if len(ii) == 0:
        return out
    q = diff - plane[:, None] * nb                             # projection, relative to v0
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    d00, d01, d11 = (e1 * e1).sum(-1), (e1 * e2).sum(-1), (e2 * e2).sum(-1)
    d20, d21 = (q * e1).sum(-1), (q * e2).sum(-1)
    den = np.maximum(d00 * d11 - d01 * d01, 1e-20)
    v = (d11 * d20 - d01 * d21) / den
    w = (d00 * d21 - d01 * d20) / den
    inside = (v >= -1e-6) & (w >= -1e-6) & (v + w <= 1 + 1e-6)
    out[ii[inside]] = True
    return out


def screw_dof(P, N, rel=0.04):
    c = P.mean(0)
    r = P - c
    L = np.sqrt((r ** 2).sum(1).mean())
    A = np.hstack([np.cross(r, N) / L, N])          # unknown x = [w*L, v]
    _, S, Vt = np.linalg.svd(A, full_matrices=False)
    B = Vt[S < rel * S[0]]                           # free twists (rows)
    prims = []
    if len(B):
        u, s, _ = np.linalg.svd(B[:, :3])
        s = np.concatenate([s, np.zeros(len(B) - len(s))]) if len(s) < len(B) else s
        rank = int((s > 0.1).sum())
        Tr = (u[:, rank:].T @ B)[:, 3:]
        tdirs = []
        for t in Tr:
            for d in tdirs:
                t = t - (t @ d) * d
            if np.linalg.norm(t) > 1e-6:
                tdirs.append(t / np.linalg.norm(t))
        for tw in u[:, :rank].T @ B:
            w, v = tw[:3] / L, tw[3:].copy()
            for d in tdirs:
                v -= (v @ d) * d
            wn = w @ w
            pitch = (w @ v) / wn
            axis, point = w / np.sqrt(wn), c + np.cross(w, v) / wn
            # refine with the cylindrical contact points: normals _|_ axis, radial lines meet the axis
            cyl = np.abs(N @ axis) < 0.2
            if cyl.sum() > 20:
                Nc, Pc = N[cyl], P[cyl]
                axis = np.linalg.eigh(Nc.T @ Nc)[1][:, 0] * np.sign(axis @ np.linalg.eigh(Nc.T @ Nc)[1][:, 0])
                keep = np.ones(len(Pc), bool)
                for _ in range(3):                                    # fit + outlier rejection
                    M = np.eye(3)[None] - Nc[keep][:, :, None] * Nc[keep][:, None, :]
                    Mq = M.sum(0) + keep.sum() * np.outer(axis, axis)  # fix position along axis
                    rhs = np.einsum("ijk,ik->j", M, Pc[keep]) + keep.sum() * np.outer(axis, axis) @ point
                    point = np.linalg.lstsq(Mq, rhs, rcond=None)[0]
                    rv = point - Pc
                    res = np.linalg.norm(rv - (rv @ axis)[:, None] * axis - (np.einsum("ij,ij->i", rv, Nc))[:, None] * Nc, axis=1)
                    keep = res < max(3 * np.median(res), 0.05)
            if axis[np.argmax(np.abs(axis))] < 0:                    # canonical sign
                axis = -axis
                pitch = -pitch
            prims.append({"type": "rot", "axis": axis, "point": point, "pitch": pitch})
        prims += [{"type": "trans", "dir": d * np.sign(d[np.argmax(np.abs(d))])} for d in tdirs]
    nr = sum(p["type"] == "rot" for p in prims)
    nt = len(prims) - nr
    name = {(0, 0): "固定 fixed", (1, 0): "旋轉副 revolute", (0, 1): "滑動副 prismatic",
            (1, 1): "圓柱副 cylindrical", (1, 2): "平面副 planar", (3, 0): "球面副 spherical"}
    jt = name.get((nr, nt), f"{nr}R{nt}T")
    if nr == 1 and nt == 0 and abs(prims[0]["pitch"]) > 0.01:
        jt = "螺旋副 helical"
    return jt, prims, S / S[0]

# ------------------------------------------------------------------ main analysis

class Assembly:
    def __init__(self, files, h=1.5, tol=0.3):
        self.names, self.T = [], []
        for f in files:
            V, F = read_stl(f)
            self.names.append(os.path.splitext(os.path.basename(f))[0])
            self.T.append(V[F])
        self.h, self.tol = h, tol
        rng = np.random.default_rng(0)
        self.S = [sample_surface(T, h, rng) for T in self.T]
        self.trees = [cKDTree(S[0]) for S in self.S]

    def contacts(self, a, b):
        PA, NA, _ = self.S[a]
        PB, NB, IB = self.S[b]
        return contact_mask(PA, NA, self.trees[b], PB, NB, IB, self.T[b], self.tol, 2.5 * self.h)

    def static_interference(self):
        res = []
        for a in range(len(self.T)):
            for b in range(a + 1, len(self.T)):
                i, _ = collide(self.T[a], self.T[b])
                if len(i):
                    res.append((self.names[a], self.names[b], len(i)))
        return res

    def infer_joints(self):
        self.joints = []
        n = len(self.T)
        for a in range(n):
            for b in range(a + 1, n):
                m = self.contacts(a, b)
                if m.sum() < 10:
                    continue
                P, N = self.S[a][0][m], self.S[a][1][m]
                P, N = np.vstack([P, self.S[b][0][self.contacts(b, a)]]), np.vstack([N, -self.S[b][1][self.contacts(b, a)]])
                jt, prims, sv = screw_dof(P, N)
                mb = self.contacts(b, a)
                self.joints.append({"a": a, "b": b, "type": jt, "prims": prims, "mask": m, "mask_b": mb,
                                    "n_contact": int(m.sum()), "sv": sv})
        return self.joints

    def moving_side(self, j, ground):
        adj = {i: set() for i in range(len(self.T))}
        for k in self.joints:
            if k is j:
                continue
            adj[k["a"]].add(k["b"])
            adj[k["b"]].add(k["a"])
        seen, stack = {ground}, [ground]
        while stack:
            for q in adj[stack.pop()] - seen:
                seen.add(q)
                stack.append(q)
        if j["a"] in seen and j["b"] in seen:
            return None, True                       # closed loop
        mov = j["b"] if j["a"] in seen else j["a"]
        comp, stack = {mov}, [mov]
        while stack:
            for q in adj[stack.pop()] - comp:
                comp.add(q)
                stack.append(q)
        return comp, False

    @staticmethod
    def pose(prim, s):
        if prim["type"] == "rot":
            R = rodrigues(prim["axis"], np.radians(s))
            p = prim["point"]
            return R, p - R @ p + prim["axis"] * prim["pitch"] * np.radians(s)
        return np.eye(3), prim["dir"] * s

    def sweep(self, j, prim, moving, ground_set):
        Tm0 = np.vstack([self.T[i] for i in moving])
        others = [i for i in range(len(self.T)) if i not in moving]
        Ts = np.vstack([self.T[i] for i in others])
        owner = np.concatenate([[i] * len(self.T[i]) for i in others])
        mov_owner = np.concatenate([[i] * len(self.T[i]) for i in moving])
        a, b = j["a"], j["b"]
        mv, st_ = (a, b) if a in moving else (b, a)              # moving / static partner
        msk = j["mask"] if mv == a else j["mask_b"]
        PM, NM = self.S[mv][0][msk], self.S[mv][1][msk]
        PS, NS, IS = self.S[st_]

        def state(s):
            R, t = self.pose(prim, s)
            i, k = collide(Tm0 @ R.T + t, Ts)
            if len(i):
                return "hit", (sorted({self.names[x] for x in mov_owner[i]}),
                               sorted({self.names[x] for x in owner[k]}))
            P, N = PM @ R.T + t, NM @ R.T                          # moving part's own contact pts
            frac = contact_mask(P, N, self.trees[st_], PS, NS, IS, self.T[st_], self.tol, 2.5 * self.h).mean()
            if frac < 0.3:
                return "lost", None
            return "ok", None

        rot = prim["type"] == "rot"
        step, smax = (2.0, 360.0) if rot else (2.0, float(np.ptp(np.vstack(self.T).reshape(-1, 3), 0).max()))
        out = {}
        for sgn in (+1, -1):
            if rot and sgn < 0 and out["+"]["reason"] != "free":
                smax = 360.0 - out["+"]["limit"]            # the two sides cover one full turn
            if rot and sgn < 0 and out["+"]["reason"] == "free":
                out["-"] = {"limit": -360.0, "reason": "free", "with": None}
                break
            prev, s, res = 0.0, 0.0, None
            while abs(s) < smax:
                s = min(abs(s) + step, smax) * sgn
                st, info = state(s)
                if st != "ok":
                    lo, hi = prev, s
                    for _ in range(14):
                        mid = (lo + hi) / 2
                        st2, info2 = state(mid)
                        if st2 == "ok":
                            lo = mid
                        else:
                            hi, st, info = mid, st2, info2
                    res = {"limit": lo, "reason": st, "with": info}
                    break
                prev = s
            out["+" if sgn > 0 else "-"] = res or {"limit": s, "reason": "free", "with": None}
        return out


def fmt_prim(p):
    if p["type"] == "rot":
        ax = np.round(p["axis"], 3) + 0.0
        pt = np.round(p["point"], 2) + 0.0
        return f"繞軸 {ax.tolist()} 通過點 {pt.tolist()}"
    return f"沿方向 {(np.round(p['dir'], 3) + 0.0).tolist()}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stl", nargs="+")
    ap.add_argument("--ground", help="part name used as ground (default: largest)")
    ap.add_argument("--tol", type=float, default=0.3, help="contact gap tolerance (mm)")
    ap.add_argument("--json", default="report.json")
    args = ap.parse_args()

    asm = Assembly(args.stl, tol=args.tol)
    names = asm.names
    g = names.index(args.ground) if args.ground else int(np.argmax([len(t) for t in asm.T]))
    print(f"零件: {names}   固定件(ground): {names[g]}\n")

    si = asm.static_interference()
    print("[1] 初始姿態干涉檢查:", "無干涉" if not si else si)

    print("\n[2] 自動推斷關節")
    joints = asm.infer_joints()
    for j in joints:
        print(f"  {names[j['a']]} <-> {names[j['b']]}: {j['type']}  (接觸取樣點 {j['n_contact']})")
        for p in j["prims"]:
            print(f"      自由度: {fmt_prim(p)}")

    print("\n[3] 運動掃描 + 干涉 / 脫離檢查")
    report = []
    for j in joints:
        moving, loop = asm.moving_side(j, g)
        tag = f"{names[j['a']]}<->{names[j['b']]}"
        if loop:
            print(f"  {tag}: 位於閉迴路, 原型暫不處理")
            continue
        for p in j["prims"]:
            r = asm.sweep(j, p, moving, g)
            unit = "°" if p["type"] == "rot" else " mm"
            print(f"  {tag}  移動件={[names[i] for i in moving]}  {fmt_prim(p)}")
            for k in ("+", "-"):
                x = r[k]
                if x["reason"] == "hit":
                    why = f"干涉: {x['with'][0]} 撞到 {x['with'][1]}"
                else:
                    why = {"lost": "脫離導引面(關節失效)", "free": "到達掃描上限, 無干涉"}[x["reason"]]
                print(f"      {k}方向 極限 {x['limit']:8.2f}{unit}  -> {why}")
            report.append({"joint": tag, "type": j["type"], "moving": [names[i] for i in moving],
                           "motion": fmt_prim(p), "unit": unit.strip(),
                           "limits": {k: {"value": round(v["limit"], 3), "reason": v["reason"],
                                          "with": v["with"]} for k, v in r.items()},
                           "prim": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in p.items()},
                           "moving_idx": sorted(moving)})
    json.dump({"parts": names, "ground": names[g], "joints": report}, open(args.json, "w"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()

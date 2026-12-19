"""Stage 3 for a full STEP layout: contacts between instances -> screw-theory DOF
-> rigid-group merging (with simple design-intent rules) -> mechanism joints."""
import pickle
import re
import time
import numpy as np
from scipy.spatial import cKDTree
from kinesim import sample_surface, contact_mask, screw_dof

TOL = 0.3          # mm, contact gap tolerance (covers faceting chord error)


class Layout:
    def __init__(self, meshes, leaves):
        self.mesh = meshes                     # rep -> (V, F, faceinfo, name)
        self.inst = []                         # (path, name, rep, M)
        for p, n, r, M in leaves:
            if r in self.mesh and not n.startswith("畐"):      # skip the room envelope box
                self.inst.append((p, n, r, M))
        self.tri_face = {r: np.repeat(np.arange(len(v[2])), [f["ntri"] for f in v[2]]) for r, v in self.mesh.items()}
        lo, hi = [], []
        for p, n, r, M in self.inst:
            V = self.mesh[r][0] @ M[:3, :3].T + M[:3, 3]
            lo.append(V.min(0))
            hi.append(V.max(0))
        self.lo, self.hi = np.array(lo), np.array(hi)
        self.names = [n for _, n, _, _ in self.inst]

    def world_tris(self, i):
        p, n, r, M = self.inst[i]
        V, F = self.mesh[r][0], self.mesh[r][1]
        from mechanism import xform
        return xform(V, M[:3, :3], M[:3, 3])[F]

    def candidate_pairs(self, margin=0.5):
        lo, hi = self.lo - margin, self.hi + margin
        n = len(lo)
        pairs = []
        for i in range(n):
            ov = np.all((lo[i] <= hi[i + 1:]) & (hi[i] >= lo[i + 1:]), 1)
            pairs += [(i, i + 1 + j) for j in np.nonzero(ov)[0]]
        return pairs

    def _tris_box(self, i, budget=1_500_000):
        """world triangles of instance i with their per-triangle min / max, cached (least recently used
        dropped first, at most `budget` triangles in all, ~180 MB): contact pairs come sorted by i, and the
        loose-part rules look at the same frame parts for every screw next to them"""
        c = self.__dict__.setdefault("_tcache", {})
        n = self.__dict__.setdefault("_tcache_n", [0])
        # keyed by the pose itself: a moved instance is a new entry (an id() of the matrix could be reused
        # by another matrix after the old one is freed, or the matrix edited in place)
        key = (i, self.inst[i][2], np.asarray(self.inst[i][3], dtype=np.float64).tobytes())
        r = c.pop(key, None)
        if r is None:
            T = self.world_tris(i)
            r = (T, T.min(1), T.max(1))
            n[0] += len(T)
            while c and n[0] > budget:
                n[0] -= len(c.pop(next(iter(c)))[0])
        c[key] = r
        return r

    def pair_contact(self, i, j, Ti=None, Tj=None):
        """Contact points (on i, normals of i) + exact face ids, restricted to the bbox overlap."""
        if Ti is None:
            Ti, Ti_lo, Ti_hi = self._tris_box(i)
        else:
            Ti_lo, Ti_hi = Ti.min(1), Ti.max(1)
        if Tj is None:
            Tj, Tj_lo, Tj_hi = self._tris_box(j)
        else:
            Tj_lo, Tj_hi = Tj.min(1), Tj.max(1)
        blo = np.maximum(self.lo[i], self.lo[j]) - 1
        bhi = np.minimum(self.hi[i], self.hi[j]) + 1
        si = np.nonzero(np.all((Ti_hi >= blo) & (Ti_lo <= bhi), 1))[0]
        sj = np.nonzero(np.all((Tj_hi >= blo) & (Tj_lo <= bhi), 1))[0]
        if len(si) == 0 or len(sj) == 0:
            return None
        A, B = Ti[si], Tj[sj]
        area = 0.5 * np.linalg.norm(np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0]), axis=1).sum()
        h = float(np.clip(np.sqrt(area / 6000), 0.7, 25))
        rng = np.random.default_rng(i * 7919 + j)
        PA, NA, IA = sample_surface(A, h, rng)
        PB, NB, IB = sample_surface(B, h, rng)
        m = contact_mask(PA, NA, cKDTree(PB), PB, NB, IB, B, TOL, 2.5 * h)
        if m.sum() < 6:
            return None
        mb = contact_mask(PB, NB, cKDTree(PA), PA, NA, IA, A, TOL, 2.5 * h)
        ri, rj = self.inst[i][2], self.inst[j][2]
        fa = self.tri_face[ri][si[IA[m]]]
        fb = self.tri_face[rj][sj[IB[mb]]]
        NA_ex = self.exact_normals(i, PA[m], NA[m], fa)
        NB_ex = self.exact_normals(j, PB[mb], NB[mb], fb)
        return {"P": PA[m], "N": NA_ex, "Pb": PB[mb], "Nb": NB_ex, "fa": fa, "fb": fb,
                "faces_i": np.unique(self.tri_face[ri][si[IA[m]]]),
                "faces_j": np.unique(self.tri_face[rj][sj[IB[mb]]]), "h": h}

    def exact_normals(self, i, P, Nf, fids):
        """Replace facet normals by exact surface normals (removes tessellation error)."""
        p, n, r, M = self.inst[i]
        info = self.mesh[r][2]
        R, t = M[:3, :3], M[:3, 3]
        N = Nf.copy()
        for f in np.unique(fids):
            k = fids == f
            fi = info[f]
            if fi["kind"] == "plane":
                ez = R @ fi["ez"]
                N[k] = ez * np.sign(Nf[k] @ ez)[:, None]
            elif fi["kind"] in ("cylinder", "cone", "torus"):
                o, ez = R @ fi["o"] + t, R @ fi["ez"]
                q = P[k] - o
                rad = q - np.outer(q @ ez, ez)
                rn = np.linalg.norm(rad, axis=1, keepdims=True)
                rad = rad / np.maximum(rn, 1e-12)
                tang = np.cross(ez, rad)
                v = Nf[k] - (np.einsum("ij,ij->i", Nf[k], tang))[:, None] * tang
                if fi["kind"] == "cylinder":
                    v = rad * np.sign(np.einsum("ij,ij->i", Nf[k], rad))[:, None]
                N[k] = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
            elif fi["kind"] == "sphere":
                o = R @ fi["o"] + t
                v = P[k] - o
                v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
                N[k] = v * np.sign(np.einsum("ij,ij->i", Nf[k], v))[:, None]
        return N

    def exact_axis(self, i, faces):
        """World-space axis of the cylindrical contact faces of instance i (if they agree)."""
        p, n, r, M = self.inst[i]
        info = self.mesh[r][2]
        cyl = [info[f] for f in faces if info[f]["kind"] in ("cylinder", "cone", "torus")]
        if not cyl:
            return None
        R, t = M[:3, :3], M[:3, 3]
        d0 = R @ cyl[0]["ez"]
        o0 = R @ cyl[0]["o"] + t
        ok = []
        for c in cyl:
            d = R @ c["ez"]
            o = R @ c["o"] + t
            if abs(abs(d @ d0) - 1) < 1e-6 and np.linalg.norm(np.cross(o - o0, d0)) < 0.05:
                ok.append(c)
        if len(ok) < len(cyl) * 0.5:
            return None
        return o0, d0, sorted({round(float(c.get("r", 0)), 3) for c in ok})


FASTENER = re.compile(r"螺|Screw|Nut|nut|挡圈|擋圈|垫|墊|GB|销|銷|JNR|锁紧|鎖緊|TBP|XUE")
BEARING = re.compile(r"轴承|軸承|BBD|6004|6008|6306")


def group_union(n, edges):
    par = list(range(n))

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    for a, b in edges:
        ra, rb = f(a), f(b)
        if ra != rb:
            par[ra] = rb
    return [f(x) for x in range(n)]

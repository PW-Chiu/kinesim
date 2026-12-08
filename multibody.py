"""Parts that are really small assemblies.

A STEP "part" may hold several solids.  Usually that is a weldment (rigid), but it can also be a
print-in-place hinge, a motor (stator + rotor), a fan (housing + impeller) or a switch (body + plunger).
Such a part is cut into rigid sub-bodies wherever two of its solids are joined by a shaft-in-hole fit
(a cylinder of one solid sitting inside a same-size or slightly larger hole of another).  Solids that just
touch stay together, so weldments are untouched.  In a CATIA file, solids lying 10 mm or more away from the
rest of their part are cut apart too (CATIA writes whole sub-assemblies as one part; a SolidWorks multi-body
part with two plates far apart is meant as one).  Whether the fit really turns is decided afterwards by the
normal contact rules.
"""
import numpy as np
from scipy.spatial import cKDTree
from mechanism import BEARING

FIT_MAX = 0.6          # largest radial clearance still called a fit (print-in-place hinges: 0.2 - 0.4 mm)
TOUCH = 0.3
APART = 10.0      # solids of one part this far from the rest are a separate body (CATIA sub-assembly parts)


def _solid_data(V, F, surfs):
    ntri = np.array([f["ntri"] for f in surfs])
    start = np.r_[0, np.cumsum(ntri)]
    sid = [f.get("solid") for f in surfs]
    order = []
    for s in sid:
        if s not in order:
            order.append(s)
    out = []
    for s in order:
        faces = [k for k, x in enumerate(sid) if x == s]
        tris = np.concatenate([np.arange(start[k], start[k + 1]) for k in faces]) if faces else np.zeros(0, int)
        cyl = []
        for k in faces:
            f = surfs[k]
            if f["kind"] != "cylinder" or f.get("r", 0) < 0.4 or ntri[k] == 0:
                continue
            P = V[F[start[k]:start[k + 1]].ravel()]
            a = (P - f["o"]) @ f["ez"]
            rel = P - f["o"] - np.outer(a, f["ez"])
            ang = np.arctan2(rel @ _perp(f["ez"])[1], rel @ _perp(f["ez"])[0])
            cover = len(np.unique(np.floor((ang + np.pi) / (np.pi / 6)).astype(int)))      # 30 degree sectors
            cyl.append(dict(o=f["o"], d=f["ez"], r=float(f["r"]), shaft=bool(f["sense"]), a0=float(a.min()),
                            a1=float(a.max()), cover=cover))
        P = V[np.unique(F[tris])] if len(tris) else np.zeros((0, 3))
        out.append(dict(id=s, faces=faces, tris=tris, cyl=cyl, lo=P.min(0) if len(P) else np.zeros(3),
                        hi=P.max(0) if len(P) else np.zeros(3)))
    return out


def _perp(d):
    e1 = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(d, e1)


def _fit(X, Y):
    """a shaft of X inside a hole of Y (or the other way round)"""
    for A, B in ((X, Y), (Y, X)):
        for s in A["cyl"]:
            if not s["shaft"] or s["cover"] < 10:
                continue
            for h in B["cyl"]:
                if h["shaft"] or h["cover"] < 8:
                    continue
                gap = h["r"] - s["r"]
                if not (-0.02 <= gap <= FIT_MAX) or abs(s["d"] @ h["d"]) < 0.9999:
                    continue
                if np.linalg.norm(np.cross(h["o"] - s["o"], s["d"])) > 0.1 + max(gap, 0.0):
                    continue
                sgn = 1.0 if s["d"] @ h["d"] > 0 else -1.0
                off = (h["o"] - s["o"]) @ s["d"]
                h0, h1 = sorted((off + sgn * h["a0"], off + sgn * h["a1"]))
                ov = min(s["a1"], h1) - max(s["a0"], h0)
                if ov >= min(1.5, 0.5 * min(s["a1"] - s["a0"], h1 - h0)) and ov > 0.3:
                    return True
    return False


def _fit_axis(X, Y):
    """like _fit but returns the axis: (o, d, a0, a1, r) of the best (longest) shaft-in-hole overlap"""
    best = None
    for A, B in ((X, Y), (Y, X)):
        for s in A["cyl"]:
            if not s["shaft"] or s["cover"] < 10:
                continue
            for h in B["cyl"]:
                if h["shaft"] or h["cover"] < 8:
                    continue
                gap = h["r"] - s["r"]
                if not (-0.02 <= gap <= FIT_MAX) or abs(s["d"] @ h["d"]) < 0.9999:
                    continue
                if np.linalg.norm(np.cross(h["o"] - s["o"], s["d"])) > 0.1 + max(gap, 0.0):
                    continue
                sgn = 1.0 if s["d"] @ h["d"] > 0 else -1.0
                off = (h["o"] - s["o"]) @ s["d"]
                h0, h1 = sorted((off + sgn * h["a0"], off + sgn * h["a1"]))
                lo, hi = max(s["a0"], h0), min(s["a1"], h1)
                if hi - lo >= min(1.5, 0.5 * min(s["a1"] - s["a0"], h1 - h0)) and hi - lo > 0.3:
                    if best is None or hi - lo > best[3] - best[2]:
                        best = (s["o"], s["d"], lo, hi, s["r"])
    return best


_FIT_CACHE = {}


def fit_axis(meshes, ra, rb):
    """designed pivot between two sub-bodies cut from one part: axis in the part frame, or None"""
    key = (id(meshes), ra, rb)
    if key not in _FIT_CACHE:
        out = None
        try:
            Sa = _solid_data(meshes[ra][0], meshes[ra][1], [dict(f, solid=0) for f in meshes[ra][2]])
            Sb = _solid_data(meshes[rb][0], meshes[rb][1], [dict(f, solid=0) for f in meshes[rb][2]])
            if Sa and Sb:
                out = _fit_axis(Sa[0], Sb[0])
        except Exception:
            out = None
        if len(_FIT_CACHE) > 5000:
            _FIT_CACHE.clear()
        _FIT_CACHE[key] = out
    return _FIT_CACHE[key]


def _touch(V, F, X, Y, rng):
    if np.any(X["lo"] > Y["hi"] + TOUCH) or np.any(Y["lo"] > X["hi"] + TOUCH):
        return False
    lo, hi = np.maximum(X["lo"], Y["lo"]) - 1.0, np.minimum(X["hi"], Y["hi"]) + 1.0
    pts = []
    for S in (X, Y):
        T = V[F[S["tris"]]]
        T = T[np.all((T.max(1) >= lo) & (T.min(1) <= hi), axis=1)]
        if not len(T):
            return False
        area = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2
        k = np.minimum(np.maximum(1, np.ceil(area / 1.0)).astype(int), 400)
        idx = np.repeat(np.arange(len(T)), k)
        s = np.sqrt(rng.random(len(idx)))
        r2 = rng.random(len(idx))
        w = np.stack([1 - s, s * (1 - r2), s * r2], 1)
        P = np.vstack([np.einsum("ij,ijk->ik", w, T[idx]), T.reshape(-1, 3)])
        pts.append(P[np.all((P >= lo) & (P <= hi), axis=1)])
    if not len(pts[0]) or not len(pts[1]):
        return False
    d, _ = cKDTree(pts[1]).query(pts[0], distance_upper_bound=TOUCH + 0.7)   # samples are ~1 mm apart
    return bool(np.min(d) < TOUCH + 0.7)


def _samples(V, F, X, lo, hi, step):
    """points on X's surface about `step` apart, in the box lo..hi"""
    T = V[F[X["tris"]]]
    T = T[np.all((T.max(1) >= lo) & (T.min(1) <= hi), axis=1)]
    if not len(T):
        return np.zeros((0, 3))
    area = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1) / 2
    k = np.minimum(np.maximum(1, np.ceil(area / step ** 2)).astype(int), 4000)
    idx = np.repeat(np.arange(len(T)), k)
    rng = np.random.default_rng(2)
    s_ = np.sqrt(rng.random(len(idx)))
    r2 = rng.random(len(idx))
    w = np.stack([1 - s_, s_ * (1 - r2), s_ * r2], 1)
    P = np.vstack([np.einsum("ij,ijk->ik", w, T[idx]), T.reshape(-1, 3)])
    return P[np.all((P >= lo) & (P <= hi), axis=1)]


def _within(V, F, X, Y, dist):
    """do X and Y come closer than dist anywhere?"""
    if np.any(X["lo"] > Y["hi"] + dist) or np.any(Y["lo"] > X["hi"] + dist):
        return False
    lo, hi = np.maximum(X["lo"], Y["lo"]) - dist, np.minimum(X["hi"], Y["hi"]) + dist
    step = max(dist / 3, 0.5)
    Px, Py = _samples(V, F, X, lo, hi, step), _samples(V, F, Y, lo, hi, step)
    if not len(Px) or not len(Py):
        return False
    return bool(cKDTree(Py).query(Px, distance_upper_bound=dist)[0].min() < dist)


def split_rep(V, F, surfs, name, apart=False):
    """-> list of (V, F, surfs) rigid sub-bodies, or None when the part stays in one piece"""
    if BEARING.search(name) or len({f.get("solid") for f in surfs}) < 2 or any("solid" not in f for f in surfs):
        return None
    S = _solid_data(V, F, surfs)
    n = len(S)
    if n < 2 or n > 60:
        return None
    dia = [float(np.linalg.norm(s_["hi"] - s_["lo"])) for s_ in S]
    # a grub screw in its threaded hole is also "a shaft in a hole": both halves must be real bodies
    fits = {(i, j) for i in range(n) for j in range(i + 1, n)
            if min(dia[i], dia[j]) >= max(4.0, 0.3 * max(dia[i], dia[j])) and _fit(S[i], S[j])}
    par = list(range(n))

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    rng = np.random.default_rng(0)
    for i in range(n):
        for j in range(i + 1, n):
            if fits and (i, j) not in fits and f(i) != f(j) and _touch(V, F, S[i], S[j], rng):
                par[f(i)] = f(j)
    size = lambda i: float(np.linalg.norm(S[i]["hi"] - S[i]["lo"]))
    roots = sorted({f(i) for i in range(n)}, key=lambda r: -max(size(i) for i in range(n) if f(i) == r))
    if not fits and not apart:
        return None
    if fits:
        if all(f(i) == f(j) for i, j in fits):
            return None                               # the fitted solids are welded together through a third one
        fit_roots = {f(i) for ij in fits for i in ij}
    else:
        # no fit, but solids far from the rest of their part: not one rigid body.  CATIA writes a whole
        # sub-assembly as one part (a stand and the plate a cylinder rod carries: the plate floats 43 mm
        # from the stand).  Each real body is cut out and the contact rules join it to whatever holds it;
        # small bits (lettering, a loose ball) still ride with the biggest body.
        # bodies drawn a few millimetres apart (a cam disc over its hub) are still one part: only bodies at
        # least APART away from each other are cut
        for i in range(n):
            for j in range(i + 1, n):
                if f(i) != f(j) and _within(V, F, S[i], S[j], APART):
                    par[f(i)] = f(j)
        roots = sorted({f(i) for i in range(n)}, key=lambda r: -max(size(i) for i in range(n) if f(i) == r))
        big = [r for r in roots if max(size(i) for i in range(n) if f(i) == r) >= max(10.0, 0.05 * size(max(range(n), key=size)))]
        if len(big) < 2:
            return None
        fit_roots = set(big)
    main = [r for r in roots if r in fit_roots]
    for r in roots:                                   # loose internal solids ride with the biggest body
        if r not in fit_roots:
            par[r] = main[0]
    ntri = np.array([s_["ntri"] for s_ in surfs])
    start = np.r_[0, np.cumsum(ntri)]
    out = []
    for r in main:
        faces = sorted(k for i in range(n) if f(i) == r for k in S[i]["faces"])
        tris = np.concatenate([np.arange(start[k], start[k + 1]) for k in faces])
        used, inv = np.unique(F[tris], return_inverse=True)
        out.append((V[used], inv.reshape(-1, 3), [surfs[k] for k in faces]))
    return out if len(out) >= 2 else None


def split(meshes, leaves, log=print, apart=False):
    """meshes: rep -> (V, F, surfs, name); leaves: [(path, name, rep, M)].  Returns the same with multi-body
    parts replaced by one rep / leaf per rigid sub-body."""
    new_mesh, sub = {}, {}
    for rep, (V, F, surfs, name) in meshes.items():
        parts = None
        try:
            parts = split_rep(V, F, surfs, name, apart)
        except Exception as e:                        # never let an odd part stop the import
            log(f"    multi-body check failed for {name}: {type(e).__name__}")
        if not parts:
            new_mesh[rep] = (V, F, surfs, name)
            continue
        keys = []
        for k, (v, f_, sf) in enumerate(parts):
            key = int(sf[0]["solid"]) if k else rep
            new_mesh[key] = (v, f_, sf, name if k == 0 else f"{name} #{k + 1}")
            keys.append(key)
        sub[rep] = keys
    if not sub:
        return meshes, leaves, 0
    new_leaves = []
    for path, name, rep, M in leaves:
        if rep in sub:
            for k, key in enumerate(sub[rep]):
                new_leaves.append((path if k == 0 else f"{path}#{k + 1}", new_mesh[key][3], key, M))
        else:
            new_leaves.append((path, name, rep, M))
    log(f"    multi-body parts split into moving sub-bodies: {len(sub)} "
        f"({', '.join(sorted({meshes[r][3] for r in sub})[:8])}{' …' if len(sub) > 8 else ''})")
    return new_mesh, new_leaves, len(sub)

"""Multi-pose ("keyframe") inference.

Layouts often contain the same sub-assembly twice: once in each motion state (e.g. cylinder
retracted / extended).  Matching the two copies part-by-part tells us
   * which parts move (non-identity transform) and which are the frame (identity),
   * the rigid bodies (parts sharing the same transform),
   * the joints: for adjacent bodies X, Y the relative motion T_X^-1 T_Y is a pure rotation
     (-> revolute, axis known), a pure translation (-> prismatic), or identity (-> same body).
"""
import collections
import numpy as np


def screw_of(T):
    R, t = T[:3, :3], T[:3, 3]
    ang = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if ang < np.radians(0.05):
        n = np.linalg.norm(t)
        return {"type": "same" if n < 0.5 else "trans", "dist": n, "dir": t / max(n, 1e-12)}
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    w /= np.linalg.norm(w)
    pitch = t @ w
    p = np.linalg.lstsq(np.eye(3) - R, t - pitch * w, rcond=None)[0]
    return {"type": "rot", "angle": np.degrees(ang), "axis": w, "point": p, "pitch": pitch}


def find_copies(L, min_pairs=8):
    """Instance index offsets k such that (i, i+k) are the same part in two places, mostly at identical
    transforms (a duplicated sub-assembly).  Returns list of (offset, [(i, j), ...])."""
    reps = np.array([r for _, _, r, _ in L.inst])
    n = len(reps)
    out = []
    for k in range(1, n):
        same = np.nonzero(reps[:n - k] == reps[k:])[0]
        if len(same) < min_pairs:
            continue
        # contiguous run of matching reps = a copied block
        runs = np.split(same, np.nonzero(np.diff(same) != 1)[0] + 1)
        for run in runs:
            if len(run) < min_pairs:
                continue
            pairs = [(int(i), int(i + k)) for i in run]
            ident = sum(np.allclose(L.inst[i][3], L.inst[j][3], atol=0.5) for i, j in pairs)
            moved = len(pairs) - ident
            if ident >= len(pairs) * 0.3 and moved >= 1:
                out.append((k, pairs))
    return out


def bodies_from_pairs(L, pairs, ang_tol=0.2, pt_tol=2.0):
    """Cluster copy-A instances by their A->B rigid transform."""
    clusters = []          # dict(T, insts, partners)
    frame = []
    for i, j in pairs:
        T = L.inst[j][3] @ np.linalg.inv(L.inst[i][3])
        if np.allclose(T, np.eye(4), atol=1e-3 * 1 + 0.5 * 0) or np.linalg.norm(T[:3, 3]) < 0.5 and \
                np.allclose(T[:3, :3], np.eye(3), atol=1e-6):
            frame.append(i)
            continue
        for c in clusters:
            D = np.linalg.inv(c["T"]) @ T
            s = screw_of(D)
            if s["type"] == "same":
                c["insts"].append(i)
                c["partner"].append(j)
                break
        else:
            clusters.append({"T": T, "insts": [i], "partner": [j]})
    return frame, clusters


def joints_between(L, bodies, frame_insts, gap=2.0):
    """bodies: list of dict(T, insts). Returns hypothesised joints between adjacent bodies (and the frame)."""
    allb = [{"T": np.eye(4), "insts": frame_insts, "name": "frame"}] + bodies
    def touching(a, b):
        la, ha = L.lo[a["insts"]].min(0) - gap, L.hi[a["insts"]].max(0) + gap
        for i in b["insts"]:
            if np.all(L.lo[i] <= ha) and np.all(L.hi[i] >= la):
                # finer: any instance pair overlapping
                for k in a["insts"]:
                    if np.all(L.lo[i] <= L.hi[k] + gap) and np.all(L.hi[i] >= L.lo[k] - gap):
                        return True
        return False
    out = []
    for x in range(len(allb)):
        for y in range(x + 1, len(allb)):
            X, Y = allb[x], allb[y]
            if not touching(X, Y):
                continue
            S = screw_of(np.linalg.inv(X["T"]) @ Y["T"])     # motion of Y seen from X (state-A coordinates)
            if S["type"] == "rot" and abs(S["pitch"]) < 1.0:
                # the axis must pass through the material of both bodies (a shared pin / hole)
                ok = True
                for B in (X, Y):
                    lo, hi = L.lo[B["insts"]].min(0) - 20, L.hi[B["insts"]].max(0) + 20
                    q = np.clip(S["point"], lo, hi)                # nearest box point to the axis point...
                    v = q - S["point"]
                    dist = np.linalg.norm(v - (v @ S["axis"]) * S["axis"])
                    if dist > 25:
                        ok = False
                if not ok:
                    continue
                out.append({"a": x, "b": y, "kind": "R", "p": S["point"], "d": S["axis"], "travel": S["angle"]})
            elif S["type"] == "trans":
                out.append({"a": x, "b": y, "kind": "P", "p": None, "d": S["dir"], "travel": S["dist"]})
            elif S["type"] == "same":
                out.append({"a": x, "b": y, "kind": "same"})
    return allb, out

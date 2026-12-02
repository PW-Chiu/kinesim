"""Evidence packets for structures the rules could not resolve (input for the AI layer)."""
import collections
import re
import numpy as np


def world_cyl_faces(L, i):
    p, n, r, M = L.inst[i]
    R, t = M[:3, :3], M[:3, 3]
    out = []
    for k, f in enumerate(L.mesh[r][2]):
        if f["kind"] in ("cylinder", "cone"):
            out.append(dict(kind=f["kind"], o=R @ f["o"] + t, d=R @ f["ez"], r=f.get("r", 0.0),
                            hole=not f["sense"], fid=k))
    return out


def axis_clusters(cyls, ang=1.0, dist=0.5):
    """group coaxial cylinder faces: [(axis point, dir, radii, n_holes, n_shafts)]"""
    cl = []
    for c in cyls:
        for g in cl:
            if abs(g["d"] @ c["d"]) > np.cos(np.radians(ang)) and np.linalg.norm(np.cross(c["o"] - g["o"], g["d"])) < dist:
                g["r"].add(round(c["r"], 1))
                g["holes" if c["hole"] else "shafts"] += 1
                break
        else:
            cl.append(dict(o=c["o"], d=c["d"] * np.sign(c["d"][np.argmax(np.abs(c["d"]))]),
                           r={round(c["r"], 1)}, holes=int(c["hole"]), shafts=int(not c["hole"])))
    return cl


def packet(L, res, A, seeds, margin=150.0, max_inst=60):
    names = L.names
    uf = A["uf"]
    seed_ids = [i for i, n in enumerate(names) if any(re.search(s, n) for s in seeds)]
    lo = L.lo[seed_ids].min(0) - margin
    hi = L.hi[seed_ids].max(0) + margin
    ids = [i for i in range(len(names)) if np.all(L.lo[i] >= lo) and np.all(L.hi[i] <= hi)]
    ids = sorted(ids, key=lambda i: -np.prod(L.hi[i] - L.lo[i] + 1))[:max_inst]
    S = set(ids)
    lines = [f"REGION bbox lo={np.round(lo).tolist()} hi={np.round(hi).tolist()}  (y = up, mm)", "PARTS:"]
    for i in ids:
        c = (L.lo[i] + L.hi[i]) / 2
        ax = axis_clusters(world_cyl_faces(L, i))
        big = sorted(ax, key=lambda a: -max(a["r"]))[:3]
        axs = "; ".join(f"axis d={np.round(a['d'], 2).tolist()} at {np.round(a['o']).tolist()} r={sorted(a['r'])} "
                        f"holes={a['holes']} shafts={a['shafts']}" for a in big)
        lines.append(f"  #{i} {names[i]}  size={np.round(L.hi[i] - L.lo[i]).tolist()} center={np.round(c).tolist()} "
                     f"group={uf.f(i)}  | {axs}")
    lines.append("CONTACTS (pair: screw-theory type, free motions):")
    for (i, j), c in res.items():
        if i in S and j in S:
            mot = []
            for p in c["prims"]:
                if p["type"] == "rot":
                    mot.append(f"rot d={np.round(p['axis'], 2).tolist()} at {np.round(p['point']).tolist()}")
                else:
                    mot.append(f"trans d={np.round(p['dir'], 2).tolist()}")
            lines.append(f"  #{i}-#{j}: {c['type']}  {'; '.join(mot)}")
    lines.append("RULE MERGES (why parts became rigid):")
    cnt = collections.Counter()
    for tag, a, b in A["merge_log"]:
        if a in S or b in S:
            cnt[(tag, A["node_name"][a][:20], A["node_name"][b][:20])] += 1
    for (tag, a, b), k in cnt.most_common(40):
        lines.append(f"  {tag}: {a} + {b}" + (f" (x{k})" if k > 1 else ""))
    return "\n".join(lines), ids

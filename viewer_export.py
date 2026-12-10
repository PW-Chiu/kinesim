"""Export the assessment as viewer data: decimated meshes (binary) + scene/markers/tracks (JSON)."""
import json
import pickle
import struct
import sys
import os
import numpy as np
import analyze_layout as al


def cluster_decimate(V, F, cell):
    """vertex clustering: snap vertices to a grid, drop collapsed triangles"""
    key = np.floor(V / cell).astype(np.int64)
    uk, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    sums = np.zeros((len(uk), 3))
    np.add.at(sums, inv, V)
    cnt = np.bincount(inv, minlength=len(uk))[:, None]
    V2 = sums / cnt
    F2 = inv[F]
    ok = (F2[:, 0] != F2[:, 1]) & (F2[:, 1] != F2[:, 2]) & (F2[:, 0] != F2[:, 2])
    F2 = F2[ok]
    if len(F2):
        F2 = np.unique(np.sort(F2, 1), axis=0, return_index=True)[1]
        F2 = inv[F][ok][np.sort(F2)]
    used = np.unique(F2)
    remap = -np.ones(len(V2), np.int64)
    remap[used] = np.arange(len(used))
    return V2[used].astype(np.float32), remap[F2].astype(np.uint32)


STATUS_COLOR = {"interference": "#e53935", "workpiece": "#fb8c00", "limit": "#fbc02d", "free": "#43a047",
                "locked": "#9e9e9e", "error": "#9e9e9e"}
STATUS_TEXT = {"interference": "干涉", "workpiece": "碰到工件", "limit": "機構極限", "free": "無干涉",
               "locked": "剛性", "error": "評估失敗"}


def inv_pose(p):
    R, t = np.asarray(p[0], float), np.asarray(p[1], float)
    return list(np.round(np.r_[R.T.ravel(), -R.T @ t], 5))


def export(wd, out_json, out_bin, target_tris=2_000_000):
    L, res = al.load(wd)
    recs = pickle.load(open(f"{wd}/assessment.pkl", "rb"))
    meta = pickle.load(open(f"{wd}/assessment_meta.pkl", "rb"))
    ghosts = set(meta.get("ghosts", []))
    from assess import _set_inst_pose
    for x, M in meta.get("relocate", {}).items():          # workpieces moved back to the first CAD pose
        _set_inst_pose(L, x, M)
    inst = [(i, r, M) for i, (p, n, r, M) in enumerate(L.inst) if i not in ghosts]
    reps = sorted({r for _, r, _ in inst})
    uses = {r: sum(1 for _, rr, _ in inst if rr == r) for r in reps}
    # choose one global decimation factor so that the drawn triangle count meets the target
    # parts that touch in the work cycles (workpiece, forks, clamps) keep near-original detail, so a
    # contact does not show as a gap
    fine = set()
    try:
        for c in pickle.load(open(f"{wd}/cycles.pkl", "rb")):
            for xs in list(c["groups"].values()) + [c["drum"]]:
                fine |= {L.inst[x][2] for x in xs}
    except Exception:
        pass

    def decimate_all(scale):
        out = {}
        for r in reps:
            V, F = L.mesh[r][0], L.mesh[r][1]
            diag = np.linalg.norm(V.max(0) - V.min(0))
            cell = 1.5 if r in fine else max(0.4, min(diag * 0.2, scale))     # absolute cell size (mm)
            out[r] = cluster_decimate(V, F, cell)
        return out
    scale = 2.0
    for _ in range(9):
        dec = decimate_all(scale)
        drawn = sum(len(dec[r][1]) * uses[r] for r in reps)
        print(f"decimation cell {scale:.1f} mm: drawn triangles {drawn:,}")
        if drawn <= target_tris:
            break
        scale *= 1.6
    # binary: per rep [nv u32][nf u32][V f32*3nv][F u32*3nf]
    blob = bytearray()
    rep_index = {}
    rep_meta = []
    for k, r in enumerate(reps):
        V, F = dec[r]
        rep_index[r] = k
        off = len(blob)
        blob += struct.pack("<II", len(V), len(F))
        blob += V.tobytes() + F.tobytes()
        rep_meta.append({"off": off, "nv": int(len(V)), "nf": int(len(F)), "name": L.mesh[r][3]})
    open(out_bin, "wb").write(bytes(blob))
    instances = []
    for i, r, M in inst:
        instances.append({"id": int(i), "rep": rep_index[r], "m": np.round(M[:3, :4].T.ravel(), 4).tolist(),
                          "name": L.names[i]})
    prep, prep_j, _A = {}, {}, {}
    try:
        _A, _mechs, _g = pickle.load(open(f"{wd}/assess_prep.pkl", "rb"))
        prep = {k: mm["ground"] for k, mm in enumerate(_mechs)}
        prep_j = {k: mm["joints"] for k, mm in enumerate(_mechs)}
    except Exception:
        pass

    def anchor_of(rec):
        """what this driver's moving part is mounted on: the driver joint's non-moving side"""
        dg = rec.get("drv_groups")
        if dg is None and rec.get("mech") in prep_j and rec.get("di") is not None:
            j = prep_j[rec["mech"]][rec["di"]]
            dg = [j["g1"], j["g2"]]
        mv = {int(g) for g in rec.get("moving", [])}
        gs = [g for g in (dg or []) if int(g) not in mv]
        if not gs:
            g = rec.get("ground", prep.get(rec.get("mech")))
            gs = [g] if g is not None else []
        xs = []
        for g in gs:
            xs += list(rec["groups"].get(g, rec["groups"].get(str(g), [])) or [])
        return sorted(int(x) for x in xs)[:300]
    cycles = []
    prep_ground = dict(prep)
    try:                                   # work cycles with gravity (cycle.py)
        for c in pickle.load(open(f"{wd}/cycles.pkl", "rb")):
            gs = list(c["groups"])
            fr = []
            for P, Dm in c["frames"]:
                row = [list(np.round(np.r_[np.ravel(P[g][0]), P[g][1]], 5)) for g in gs]
                row.append(list(np.round(np.r_[np.ravel(Dm[0]), Dm[1]], 5)))
                fr.append(row)
            gi = gs.index(prep_ground.get(c["mech"])) if prep_ground.get(c["mech"]) in gs else -1
            names_ = {int(g): (L.names[xs[0]].split("_默认")[0][:14] if xs else str(g)) for g, xs in c["groups"].items()}
            st = {}
            for k_, val in (c.get("stats") or {}).items():
                if k_.startswith("peak_") and k_ != "peak_force":
                    who = k_[5:]
                    st[k_] = {"who": "固定件／滾筒" if who == "fixed" else names_.get(int(who), who), "N": round(float(val)),
                              "t": round(float(c["stats"].get("t_" + k_, 0.0)), 2)}
                elif not k_.startswith("t_"):
                    st[k_] = round(float(val), 1)
            cycles.append({"mech": c["mech"], "groups": [c["groups"][g] for g in gs], "drum": c["drum"], "frames": fr,
                           "ground": gi, "dt": c.get("dt"), "dynamic": bool(c.get("dynamic")), "stats": st})
    except Exception:
        pass
    import re as _re
    ACT = _re.compile(r"motor|马达|馬達|电机|電機|stepper|nema|servo|伺服|减速|減速|reducer|gearmotor|cylinder|气缸|氣缸|氣壓缸|"
                      r"油压缸|油壓缸|actuator|电动缸|電動缸|动力|動力|power|drive|驅動|驱动|链轮|鏈輪|sprocket|pulley|同步轮|同步輪|带轮|帶輪|"
                      r"齿轮|齒輪|gear|leadscrew|丝杆|絲桿|ball ?screw|\bSC-?\d|\bCDQ|\bMGP|\bSDA", _re.I)

    def powered(rec):
        """does something drive this motion (a motor / cylinder on the moving bodies, or a cylinder joint)?
        Otherwise it is moved by hand or by the workpiece (doors, hinged covers, idle rollers).
        Decided by the drive-source propagation (actuation.py) when it could tell; the name test is only the
        fallback for files without any recognisable drive."""
        dv = rec.get("drive") or {}
        if dv.get("powered") is not None:
            return bool(dv["powered"])
        if ACT.search(str(rec.get("driver", ""))):
            return True
        for g in rec.get("moving", []):
            for x in rec["groups"].get(g, rec["groups"].get(str(g), [])):
                if x < len(L.names) and ACT.search(L.names[x]):
                    return True
        return False
    markers = []
    for k, rec in enumerate(recs):
        if "moving" not in rec:
            continue
        track = rec.get("track", [])
        moving = rec["moving"]
        tr = []
        I_ = (np.eye(3), np.zeros(3))
        for s, poses in track:
            pg = lambda g: poses.get(str(g)) or poses.get(int(g)) or I_      # a body left out stood still
            tr.append([round(s, 3)] + [np.round(np.r_[np.asarray(pg(g)[0]).ravel(), np.asarray(pg(g)[1])], 5).tolist()
                                       for g in moving])
        hit_ids = sorted({int(b) for a, b in rec.get("hit_inst", [])})
        markers.append({
            "id": k, "status": rec["status"], "color": STATUS_COLOR.get(rec["status"], "#9e9e9e"),
            "status_text": STATUS_TEXT.get(rec["status"], rec["status"]),
            "pos": rec["pivot"], "axis": rec["axis"], "kind": rec.get("kind", "R"),
            "driver": rec.get("driver", ""), "parts": rec.get("parts", ""), "tested": rec.get("tested", ""),
            "plus": rec.get("plus"), "minus": rec.get("minus"), "note": rec.get("note", ""), "with": rec.get("with", ""),
            "reused": bool(rec.get("reused")), "initial": rec.get("initial", []),
            "bodies": [[int(x) for x in rec["groups"][g if g in rec["groups"] else str(g)]] for g in moving],
            "hits": hit_ids, "track": tr, "hit_from": rec.get("hit_from"),
            "hit_pairs": sorted({(int(a), int(b)) for a, b in rec.get("hit_inst", [])}),
            "powered": powered(rec),
            "drive_why": (rec.get("drive") or {}).get("why", ""),
            # what this mechanism is mounted on (its fixed base only): lets a roller ride on a moving fork
            "anchor": anchor_of(rec), "mech": int(rec.get("mech", -1)),
            "payload": [{"body": moving.index(int(g)), "ids": [int(b) for b in bs], "dir": 1 if k == "+" else -1,
                         "release": (d["release"]["s"] if d.get("release") else None),
                         "rpose": (list(np.round(np.r_[np.ravel(d["release"]["pose"][g][0]), d["release"]["pose"][g][1]], 5))
                                   if d.get("release") else None),
                         "pickup": (d["pickup"]["s"] if d.get("pickup") else None),
                         "mode": list(d.get("mode", [])),
                         "pinv": (inv_pose(d["pickup"]["pose"][g]) if d.get("pickup") else None)}
                        for k, d in (rec.get("payload") or {}).items() for g, bs in d["groups"].items() if int(g) in moving]})
    lo = np.min([L.lo[i] for i, _, _ in inst], 0)
    hi = np.max([L.hi[i] for i, _, _ in inst], 0)
    # what the user may want to correct: single-screw joints that could be pivots, and what counts as workpiece
    cands, wps, ovr = [], [], {}
    try:
        for c in _A.get("screw_cands", []):
            ps = [L.names[x] if x < len(L.names) else "" for x in c["parts"]]
            cands.append({"key": c["key"], "on": bool(c["on"]), "hint": bool(c["hinted"]),
                          "ids": sorted({int(x) for x in list(c["parts"]) + list(c["fasteners"]) if int(x) < len(L.names)}),
                          "parts": "、".join(sorted(set(ps[1:]))[:3]), "base": ps[0] if ps else "",
                          "screw": "、".join(sorted({L.names[x] for x in c["fasteners"]})[:2])})
        cands.sort(key=lambda c: (not c["on"], not c["hint"], c["parts"]))
        cands = cands[:400]
    except Exception:
        cands = []
    try:
        if os.path.exists(f"{wd}/workpieces.json"):
            wps = json.load(open(f"{wd}/workpieces.json", encoding="utf-8"))
        if os.path.exists(f"{wd}/overrides.json"):
            ovr = json.load(open(f"{wd}/overrides.json", encoding="utf-8"))
    except Exception:
        pass
    flow = None
    try:                                   # workpieces running along the line (lineflow.py)
        import lineflow
        flow = lineflow.view_data(wd, L)
    except Exception as e:
        print("line flow skipped:", e)
    # which way is up: Y unless the machine has vertical lead screws along another axis (a printer drawn Z-up)
    up = [0, 1, 0]
    hax = [np.asarray(r["axis"], float) for r in recs if r.get("kind") == "H" and r.get("axis") is not None]
    if hax:
        k = int(np.argmax(np.abs(hax[0])))
        if abs(hax[0][k]) > 0.99 and k != 1:
            up = [0, 0, 0]
            up[k] = 1
    elif flow and flow.get("up"):          # or the workpieces on its line stand along another axis (a CATIA line drawn Z-up)
        fu = np.asarray(flow["up"], float)
        k = int(np.argmax(np.abs(fu)))
        if abs(fu[k]) > 0.99 and k != 1:
            up = [0, 0, 0]
            up[k] = int(np.sign(fu[k]))
    scene = {"bbox": [lo.tolist(), hi.tolist()], "up": up, "reps": rep_meta, "instances": instances,
             "markers": markers, "cycles": cycles, "title": "運動評估",
             "belts": [b for b in meta.get("belts", []) if b["belt"] not in ghosts],
             "chains": meta.get("chains", []), "flow": flow,
             "fix": {"cands": cands, "workpieces": wps, "overrides": ovr, "notes": list(_A.get("user_notes", []) if isinstance(_A, dict) else [])}}
    json.dump(scene, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    print("reps", len(reps), "instances", len(instances), "markers", len(markers),
          "bin MB", round(len(blob) / 1e6, 2), "json MB", round(len(json.dumps(scene)) / 1e6, 2))


if __name__ == "__main__":
    export(sys.argv[1], sys.argv[2], sys.argv[3])


def standalone(view_dir, out_html, title=None):
    """one HTML file with the scene and mesh inside: opens with a double click, no server needed"""
    import base64
    own = os.path.join(view_dir, "index.html")
    page = open(own if os.path.exists(own) else os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewer", "index.html"),
                encoding="utf-8").read()
    scene = open(os.path.join(view_dir, "scene.json"), encoding="utf-8").read().replace("</", "<\\/")
    mesh = base64.b64encode(open(os.path.join(view_dir, "mesh.bin"), "rb").read()).decode("ascii")
    tag = ('<script type="application/json" id="embedded-scene">' + scene + '</script>\n'
           '<script type="text/plain" id="embedded-mesh">' + mesh + '</script>\n')
    i = page.index("<script")
    page = page[:i] + tag + page[i:]
    if title:
        page = page.replace("<title>", "<title>" + title + " · ", 1)
    open(out_html, "w", encoding="utf-8").write(page)
    return out_html

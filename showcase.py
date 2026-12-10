"""A presentation page of the line running: one self-contained HTML file (no internet needed, opens by double
click) for showing the customer what the line looks like when it works -- also on an old computer and over a
slow connection:

- a picture of the line comes first in the file, then a light model with the motion (plays as soon as that much
  has arrived), then a detailed model that only fast computers unpack;
- geometry: the STEP file's own tessellation, simplified within a distance the eye cannot see (lod.py);
- materials: from the part names (painted frame, stainless rollers, anodised cylinders, motors, fasteners, the
  workpiece ...), changeable on the page;
- motion: what the 3D view was playing when it was recorded (whole-line simulation, line flow, all drives), or
  without a recording every driven mechanism going back and forth;
- the page (viewer/showcase.html) measures how fast it draws and picks its own quality; without a graphics card
  it draws on the processor.

build(wd, rec) -> path of showcase.html in the job folder."""
import base64
import gzip
import html as html_
import io
import json
import os
import pickle
import re

import numpy as np

FLOOR = ("floor", "地板", "Floor plate", "#e6e9ec", 0.0, 0.9, None)
LIGHT, FINE = 180_000, 1_000_000      # triangles drawn at most (all instances) in the light / detailed model

# material groups: (key, label zh, label en, colour, metalness, roughness, name pattern)
MATS = [
    ("work", "工件", "Workpiece", "#2f6db5", 0.35, 0.35, None),
    ("pallet", "棧板", "Pallet", "#a9835a", 0.0, 0.8, None),
    ("cyl", "氣缸", "Air cylinders", "#d3d7dc", 0.9, 0.28,
     r"气缸|氣缸|氣壓缸|cylinder|\b(ESNU|DSBC|DSBG|DSN|DNC|ADN|ADVU|DFM|DGSL|DHDS|EG|MGP|CDQ|CQ2|SDA|SC|SCA2|TN|TCL|MAL|MI|ACQ|HFZ|STM)-?\d"),
    ("motor", "馬達／減速機", "Motors / gearboxes", "#3b5f86", 0.25, 0.42,
     r"电机|電機|马达|馬達|motor|减速|減速|reducer|gear ?box|gearmotor|servo|伺服|stepper|nema|\bYB\d|\bYE\d|\bSEW\b"),
    ("rubber", "膠輪／PVC", "Rubber / PVC", "#7d838a", 0.0, 0.6, r"PVC|胶|膠|rubber|聚氨酯|\bPU\b|包胶|包膠|nylon|尼龍|尼龙"),
    ("roller", "滾筒", "Rollers", "#c9cdd2", 1.0, 0.3, r"滚筒|滾筒|滚轮|滾輪|托辊|托輥|roller|idler"),
    ("bearing", "軸承座", "Bearings", "#8d939a", 1.0, 0.3,
     r"bearing|轴承|軸承|\bUC[PFLT]|\bBBD|\bTBP|\b6\d{3}(-2RS|ZZ)|\bSKF|\bNSK"),
    ("chain", "鏈條／鏈輪", "Chains / sprockets", "#43474d", 0.9, 0.45, r"链|鏈|chain|sprocket"),
    ("fast", "螺絲／扣件", "Fasteners", "#5d6168", 0.9, 0.35,
     r"screw|bolt|nut|washer|螺|垫圈|墊圈|墊片|垫片|\bDIN[ -]?\d|\bISO[ -]?\d|\bGB/?T|\bM\d{1,2}(x|×|\b)|pin\b|销|銷"),
    ("cover", "外罩／護板", "Covers / guards", "#e4e6e8", 0.05, 0.5, r"罩|防护|防護|cover|guard|门|門|panel|面板|钣金|鈑金"),
    ("profile", "鋁型材", "Aluminium profiles", "#c4c9cf", 0.85, 0.38, r"型材|profile|铝|鋁|alu"),
    ("frame", "機架", "Frame", "#cfd3cf", 0.15, 0.5, r"机架|機架|支架|架|frame|beam|base|底座|立柱|方管|槽钢|槽鋼|角钢|角鋼|column|stand"),
    ("other", "其他零件", "Other parts", "#b5bac1", 0.3, 0.45, None),
]


def _mat_of(name, is_wp):
    if is_wp:
        return 0
    for k, m in enumerate(MATS):
        if m[6] and re.search(m[6], name, re.I):
            return k
    return len(MATS) - 1


def _quat(R):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(R).as_quat()          # x, y, z, w


def _rt(m16):
    m = np.asarray(m16, float)
    R = np.array([[m[0], m[4], m[8]], [m[1], m[5], m[9]], [m[2], m[6], m[10]]])
    return R, m[12:15]


def _default_motion(L, recs, ids_rest):
    """without a recording: every mechanism with a track goes back and forth (8 s), in the drawn scene"""
    frames = []
    movers = []
    for r in recs:
        tr = r.get("track") or []
        if len(tr) < 2 or r.get("status") in ("locked", "error"):
            continue
        movers.append(r)
    n = 80
    for f in range(n):
        u = f / (n - 1)
        u = 1 - abs(2 * u - 1)                            # there and back
        items = []
        done = set()
        for r in movers:
            tr = r["track"]
            k = min(len(tr) - 1, int(round(u * (len(tr) - 1))))
            P = tr[k][1]
            for g in r.get("moving", []):
                if g not in P:
                    continue
                Rg, tg = np.asarray(P[g][0], float).reshape(3, 3), np.asarray(P[g][1], float)
                for x in r["groups"].get(g, []):
                    x = int(x)
                    if x in done or x not in ids_rest:
                        continue
                    done.add(x)
                    R0, t0 = ids_rest[x]
                    items.append((x, Rg @ R0, Rg @ t0 + tg))
        frames.append((f * 0.1, items, []))
    return frames, []


def build(wd, rec=None, out=None, log=print):
    import analyze_layout as al
    import workpiece
    L, res = al.load(wd)
    meta = {}
    try:
        meta = pickle.load(open(os.path.join(wd, "assessment_meta.pkl"), "rb"))
    except Exception:
        pass
    ghosts = set(meta.get("ghosts", []))
    from assess import _set_inst_pose
    for x, M in meta.get("relocate", {}).items():
        _set_inst_pose(L, x, M)
    wp = workpiece.install(wd, L, res)
    inst = [(i, r, np.asarray(M, float)) for i, (p, n, r, M) in enumerate(L.inst) if i not in ghosts]
    vreps = sorted({r for _, r, _ in inst})                  # the 3D view's rep numbering (viewer_export)

    def fids(r):
        V, F, faces = L.mesh[r][0], L.mesh[r][1], L.mesh[r][2]
        nt = [int(f.get("ntri", 0)) for f in faces] if isinstance(faces, list) else []
        if nt and sum(nt) == len(F):
            return np.repeat(np.arange(len(nt)), nt)
        return np.arange(len(F))                             # unknown faces: by angle only
    # ---- generated workpieces from the recording (the drum / pallet of the whole-line simulation)
    extra_geo = {}
    if rec:
        for k, g in (rec.get("gen") or {}).items():
            V = np.asarray(g["V"], float).reshape(-1, 3)
            F = np.asarray(g["F"], np.int64).reshape(-1, 3)
            tm = g.get("mats")                     # per triangle: material key ("work", "pallet")
            extra_geo[int(k)] = (V, F, list(tm) if tm and len(tm) == len(F) else None)

    shapes = []                                              # (V, F, face ids); simplified below
    key_of = {}
    for r in vreps:
        key_of[r] = len(shapes)
        shapes.append((L.mesh[r][0].astype(np.float64), L.mesh[r][1].astype(np.int64), fids(r)))
    gen_shape = {}
    mat_ix = {m[0]: i for i, m in enumerate(MATS)}
    for k, (V, F, tm) in extra_geo.items():
        groups = {}
        for t, key in enumerate(tm or ["work"] * len(F)):
            groups.setdefault(mat_ix.get(key, 0), []).append(t)
        gen_shape[k] = []
        for mi_, rows in groups.items():
            used, Fl = np.unique(F[rows], return_inverse=True)
            gen_shape[k].append((len(shapes), mi_))
            shapes.append((V[used], Fl.reshape(-1, 3), np.arange(len(rows))))

    # ---- parts
    names = {i: L.names[i] for i, _, _ in inst}
    parts = []
    mat_of_id = {}
    ids_rest = {}
    for i, r, M in inst:
        nm = names[i] + " " + str(L.mesh[r][3])
        mat = _mat_of(nm, bool(wp.search(L.names[i])))
        parts.append([int(i), key_of[r], mat, np.round(M[:3, :4].T.ravel(), 4).tolist()])
        mat_of_id[int(i)] = mat
        ids_rest[i] = (M[:3, :3], M[:3, 3])

    # ---- motion
    hidden = []
    if rec and rec.get("frames"):
        hidden = [int(x) for x in rec.get("hidden", [])]
        frames = []
        cur = {}                                   # the view sends only what changed since the last frame
        for fr in rec["frames"]:
            for x in fr.get("m", []):
                cur[int(x[0])] = _rt(x[1:17])
            items = [(k,) + v for k, v in cur.items()]
            ex = []
            for x in fr.get("x", []):
                rep = int(x[0])
                if rep in gen_shape:
                    for sh, mi_ in gen_shape[rep]:
                        ex.append((sh, mi_) + _rt(x[-16:]))
                elif 0 <= rep < len(vreps):
                    m_ = x[1] if len(x) > 17 else 0
                    # "#<id>": a copy of that part (an added roller, a part moved by a fix suggestion)
                    m_ = mat_of_id.get(int(m_[1:]), len(MATS) - 1) if isinstance(m_, str) else int(m_)
                    ex.append((key_of[vreps[rep]], m_) + _rt(x[-16:]))
            frames.append((float(fr["t"]), items, ex))
        frames = _steady_slots(frames)
        t0 = frames[0][0]
        frames = [(t - t0, a, b) for t, a, b in frames]
    else:
        recs = pickle.load(open(os.path.join(wd, "assessment.pkl"), "rb"))
        frames, _ = _default_motion(L, recs, ids_rest)
    movers = sorted({x[0] for _, items, _ in frames for x in items})
    mi = {x: k for k, x in enumerate(movers)}
    nS = max((len(ex) for _, _, ex in frames), default=0)
    nF = len(frames)
    Q = np.zeros((nF, len(movers), 4), np.int16)
    T = np.zeros((nF, len(movers), 3), np.float32)
    for k, x in enumerate(movers):                              # rest pose where a frame does not list it
        R0, t0 = ids_rest.get(x, (np.eye(3), np.zeros(3)))
        Q[:, k] = np.round(_quat(R0) * 32767).astype(np.int16)
        T[:, k] = t0
    SR = -np.ones((nF, max(nS, 1)), np.int16)
    SM = np.zeros((nF, max(nS, 1)), np.int8)
    SQ = np.zeros((nF, max(nS, 1), 4), np.int16)
    ST = np.zeros((nF, max(nS, 1), 3), np.float32)
    for f, (t, items, ex) in enumerate(frames):
        if items:
            ks = [mi[x[0]] for x in items]
            Rs = np.array([x[1] for x in items])
            q = _quat(Rs)
            # keep the sign continuous over time (no flip on the way)
            Q[f, ks] = np.round(q * 32767).astype(np.int16)
            T[f, ks] = np.array([x[2] for x in items])
        for s, e in enumerate(ex):
            if e is None:
                continue
            sh, mat, R, tt = e
            SR[f, s] = sh
            SM[f, s] = mat
            SQ[f, s] = np.round(_quat(R) * 32767).astype(np.int16)
            ST[f, s] = tt
    times = np.array([t for t, _, _ in frames], np.float32)
    ctr = np.array([(V.min(0) + V.max(0)) / 2 for V, _, _ in shapes])
    sh_of = {p[0]: p[1] for p in parts}
    mc = np.array([ctr[sh_of[x]] if x in sh_of else np.zeros(3) for x in movers]).reshape(-1, 3)
    Q, TC = _smooth_motion(Q, T, np.broadcast_to(mc, T.shape), np.zeros(Q.shape[:2], int))
    SQc, STC = _smooth_motion(SQ, ST, ctr[np.maximum(SR, 0)], SR)
    anim, off = _pack_motion(times, Q, TC, SR, SM, SQc, STC)
    title = "產線展示"
    try:
        title = json.load(open(os.path.join(wd, "status.json"), encoding="utf-8")).get("name", title)
        title = re.sub(r"\.(step|stp|igs|iges)$", "", title, flags=re.I)
    except Exception:
        pass
    title = (rec or {}).get("title") or title
    up = np.asarray((rec or {}).get("up") or [0, 1, 0], float)
    hid = set(hidden)
    parts = [p for p in parts if p[0] not in hid]

    # ---- what the view is fitted to: without a floor plate or hall far larger than everything standing on it
    boxes = []
    for p in parts:
        V = shapes[p[1]][0]
        lo, hi = V.min(0), V.max(0)
        c = np.array([[lo[0], hi[0]][k & 1] for k in range(8)]), np.array([[lo[1], hi[1]][k >> 1 & 1] for k in range(8)]), \
            np.array([[lo[2], hi[2]][k >> 2 & 1] for k in range(8)])
        M = np.asarray(p[3]).reshape(4, 3)
        w = np.stack(c, 1) @ M[:3] + M[3]
        boxes.append((w.min(0), w.max(0), p))
    boxes.sort(key=lambda b: -np.linalg.norm(b[1] - b[0]))
    un = lambda B: (np.min([b[0] for b in B], 0), np.max([b[1] for b in B], 0))
    dg = lambda b: float(np.linalg.norm(b[1] - b[0]))
    box, rest = un(boxes), boxes
    full = box
    for _ in range(2):
        if len(rest) < 4 or dg(un(rest[1:])) > 0.55 * dg(box):
            break
        rest[0][2][2] = len(MATS)                            # drawn as floor, lighter than what stands on it
        rest = rest[1:]
        box = un(rest)
    R_ = dg(box) / 2

    # ---- the light and the detailed model
    draws = np.zeros(len(shapes))                            # how often each shape is drawn at once
    for p in parts:
        draws[p[1]] += 1
    for k in range(len(shapes)):
        draws[k] += max((int((row == k).sum()) for row in SR), default=0)
    need = [k for k in range(len(shapes)) if draws[k]]
    tols = [R_ * x for x in (4e-5, 8e-5, 1.6e-4, 3.2e-4, 6.4e-4, 1.2e-3, 2.4e-3)]
    jobs = [(i,) + shapes[k] + (tols,) for i, k in enumerate(need)]
    jobs.sort(key=lambda j: -len(j[2]))
    if sum(len(j[2]) for j in jobs) < 60000:                 # small: not worth starting processes
        lv = dict(_levels(j) for j in jobs)
    else:
        from parallel import pool_map
        lv = dict(pool_map(min(8, max(1, (os.cpu_count() or 2) // 2)), _levels, jobs))
    levels = [lv.get(i) or [shapes[k]] * len(tols) for i, k in enumerate(need)]
    def pick(budget, first, last, n_of):
        """the level of detail of every shape: the ones costing the most triangles get coarser first"""
        at = dict.fromkeys(need, first)
        lev = dict(zip(need, levels))
        size = lambda k: len(lev[k][at[k]][1]) * n_of[k]
        total = sum(size(k) for k in need)
        while total > budget:
            k = max((k for k in need if at[k] < last and n_of[k]), key=size, default=None)
            if k is None:
                break
            total -= size(k)
            at[k] += 1
            total += size(k)
        return {k: lev[k][at[k]] for k in need}, total
    fine, nf = pick(FINE, 1 if R_ > 2000 else 0, 5, draws)
    light, nl = pick(LIGHT, 3, 3, draws)
    unseen = []
    if nl > LIGHT:                                           # parts nobody sees from outside (bearings in the rollers)
        coarse = {k: lv_[5] for k, lv_ in zip(need, levels)}
        tri = [(p[1], np.asarray(p[3]).reshape(4, 3)) for p in parts]
        views = [(yaw, pitch) for yaw in np.arange(0, 6.2, np.pi / 4) for pitch in (0.1, 0.6)] + [(0.4, 1.45), (2.0, -0.2), (5.1, -0.2)]
        jobs = [(coarse, tri, up, box, v_) for v_ in views]
        from parallel import pool_map
        seen = np.zeros(len(parts))
        for x in pool_map(min(6, max(1, (os.cpu_count() or 2) // 2)), _seen, jobs):
            seen = np.maximum(seen, x)
        moves = set(movers)
        outside = {id(b[2]) for b in boxes} - {id(b[2]) for b in rest}
        for p, n_ in zip(parts, seen):
            V = shapes[p[1]][0]
            if n_ < 4 and id(p) not in outside and (p[0] not in moves or np.linalg.norm(np.ptp(V, axis=0)) < 0.03 * R_):
                unseen.append(p[0])
        hide = set(unseen)
        n_l = draws.copy()
        for p in parts:
            if p[0] in hide:
                n_l[p[1]] -= 1
        light, nl = pick(LIGHT, 3, 5, n_l)
        light = {k: m for k, m in light.items() if n_l[k]}
    import lod
    pack = lambda m: _pack({k: (lod.corners(*x) if len(x[1]) else None) for k, x in m.items()}, len(shapes))
    gl_, bl_ = pack(light)
    gf_, bf_ = pack(fine)
    log(f"showcase: light {int(nl):,} triangles drawn, without {len(unseen)} parts hidden inside others; detailed {int(nf):,}")

    note = (rec or {}).get("note", "")
    sc = {"title": title, "parts": parts, "mats": [list(m[:6]) for m in MATS + [FLOOR]],
          "names": {str(p[0]): names[p[0]] for p in parts},
          "box": [box[0].round(2).tolist(), box[1].round(2).tolist()], "full": [full[0].round(2).tolist(), full[1].round(2).tolist()],
          "up": up.tolist(), "movers": movers, "nF": nF, "nS": int(nS), "anim": off, "note": note, "geo": gl_, "unseen": unseen,
          "mc": mc.round(3).tolist(), "ctr": ctr.round(3).tolist()}

    def payload(js, *blobs):                                 # [length of the JSON][JSON][binary ...], 4-byte aligned
        j = json.dumps(js, ensure_ascii=False, separators=(",", ":")).encode()
        j += b" " * (-len(j) % 4)
        b = len(j).to_bytes(4, "little") + j
        for x in blobs:
            b += bytes(x) + b"\0" * (-len(x) % 4)
        return base64.b64encode(gzip.compress(b, 9, mtime=0)).decode()
    sc["geoAt"] = len(anim) + (-len(anim) % 4)
    b1, b2 = payload(sc, anim, bl_), payload({"geo": gf_}, bf_)

    def chunks(which, b, size):                              # in pieces: the page shows how far it is, uses what came
        n_ = (len(b) + size - 1) // size
        return "\n".join(f'<script>KS({which},{i},{n_},"{b[i * size:(i + 1) * size]}")</script>' for i in range(n_))
    try:
        pic = _poster(light, parts, SR, SM, SQ, ST, up, box)
        pic = "data:image/jpeg;base64," + base64.b64encode(pic).decode()
    except Exception as e:
        log(f"showcase: no picture ({e!r})")
        pic = ""
    page = PAGE.replace("%TITLE%", html_.escape(title)).replace("%NOTE%", html_.escape(note)).replace("%POSTER%", pic) \
        .replace("<!--LIGHT-->", chunks(0, b1, 24000)).replace("<!--FINE-->", chunks(1, b2, 96000))
    out = out or os.path.join(wd, "showcase.html")
    open(out, "w", encoding="utf-8").write(page)
    log(f"showcase: {out} ({len(page) / 2 ** 20:.2f} MB: picture {len(pic) // 1024} KB, light model {len(b1) // 1024} KB, "
        f"detailed {len(b2) // 1024} KB; {nF} frames, {len(movers)} moving parts)")
    return out


def _levels(job):
    import lod
    i, V, F, fid, tols = job
    return i, lod.simplify(V, F, fid, tols)


def _smooth_motion(Q, T, C, S):
    """turns and the positions of the parts' centres C (the page goes straight from frame to frame: a part must
    turn about itself, not about a far CAD origin), averaged over neighbouring frames (1 2 1): the mechanisms'
    tracks are stored in steps, which shows as trembling.  S: the shape shown; no averaging across a change"""
    q = Q.astype(np.float64) / 32767
    for f in range(1, len(q)):
        q[f][(q[f] * q[f - 1]).sum(-1) < 0] *= -1
    x, y, z, w = np.moveaxis(q, -1, 0)
    u = np.stack([x, y, z], -1)
    P = C + 2 * np.cross(u, np.cross(u, C) + w[..., None] * C) + T
    if len(q) > 2:
        def avg(a):
            d = np.diff(a, axis=0) * ((S[1:] == S[:-1]) & (np.linalg.norm(np.diff(P, axis=0), axis=-1) < 150))[..., None]
            out = a.copy()
            out[1:-1] += (d[1:] - d[:-1]) / 4
            return out
        q, P = avg(q), avg(P)
    q /= np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-9)
    return np.round(q * 32767), P


def _pack_motion(t, Q, T, SR, SM, SQ, ST):
    """per moving part the change from frame to frame (0.02 mm, 1/8000 turn vector), in byte planes"""
    b = bytearray(np.asarray(t, "<f4").tobytes())
    off = {"t": 0}

    def put(nm, a, unit, bits):                              # frames x parts x numbers
        off[nm] = len(b)
        q = np.round(a / unit).astype(np.int64).transpose(1, 2, 0)
        d = np.diff(q, axis=2, prepend=0).ravel()
        z = ((d << 1) ^ (d >> 63)).astype(np.uint32)
        for k in range(bits // 8):
            b.extend((z >> 8 * k & 255).astype(np.uint8).tobytes())

    def steady(q):                                           # q and -q are the same turn: no jumps between them
        q = q.astype(np.float64)
        for f in range(1, len(q)):
            q[f][(q[f] * q[f - 1]).sum(-1) < 0] *= -1
        return q
    put("q", steady(Q), 4, 16)
    put("tr", T, 0.02, 32)
    put("sr", SR[:, :, None], 1, 16)
    put("sm", SM[:, :, None], 1, 16)
    put("sq", steady(SQ), 4, 16)
    put("st", ST, 0.02, 32)
    return b, off


def _pack(ms, n):
    """positions (16 bit in the shape's box) and triangles as differences, split into byte planes: small after gzip.
    Normals are not sent; the page works them out."""
    b = bytearray()
    ents = []
    for k in range(n):
        m = ms.get(k)
        if m is None:
            ents.append(0)
            continue
        P, I = m
        lo = P.min(0)
        span = np.maximum(P.max(0) - lo, 1e-6)
        lv = 4095 if span.max() < 400 else 16383             # 0.1 mm or better up to 400 mm, else 14 bit
        q = np.round((P - lo) / span * lv).astype(np.int32)
        d = np.diff(q, axis=0, prepend=0)
        z = ((d << 1) ^ (d >> 31)).astype(np.uint16).T.ravel()
        i = I.ravel().astype(np.int64)
        top = np.maximum.accumulate(np.r_[-1, i[:-1]]) + 1   # the next unused vertex
        e = (top - i).astype(np.uint32)                      # 0: a new vertex
        ents.append([lo.round(3).tolist(), span.round(3).tolist(), lv, len(P), len(i), len(b)])
        for a in (z & 255, z >> 8, e & 255, e >> 8 & 255, e >> 16):
            b.extend(a.astype(np.uint8).tobytes())
    return ents, b


def _steady_slots(frames):
    """a workpiece keeps its place in the list from frame to frame (one leaving the line must not shift the
    others, which would make them jump)"""
    prev, out = [], []
    for t, items, ex in frames:
        cur = [None] * len(prev)
        left = list(range(len(ex)))
        for s, p in enumerate(prev):
            if p is None:
                continue
            best, bd = None, 120.0
            for e in left:
                if ex[e][0] == p[0] and ex[e][1] == p[1]:
                    d = float(np.abs(ex[e][3] - p[3]).sum())
                    if d < bd:
                        best, bd = e, d
            if best is not None:
                cur[s] = ex[best]
                left.remove(best)
        for e in left:
            for s in range(len(cur)):
                if cur[s] is None and (s >= len(prev) or prev[s] is None):
                    cur[s] = ex[e]
                    break
            else:
                cur.append(ex[e])
        out.append((t, items, cur))
        prev = cur
    return out


def view_of(up, box, aspect, yaw=-0.75, pitch=0.42):
    """the page's own first view (fit() in showcase.html)"""
    U = up / np.linalg.norm(up)
    E1 = np.cross(U, [1, 0, 0] if abs(U[0]) < 0.9 else [0, 1, 0])
    E1 /= np.linalg.norm(E1)
    E2 = np.cross(U, E1)
    d = np.cos(pitch) * (np.cos(yaw) * E1 + np.sin(yaw) * E2) + np.sin(pitch) * U
    r = np.cross(-d, U)
    r /= np.linalg.norm(r)
    v = np.cross(r, -d)
    c = (box[0] + box[1]) / 2
    th = np.tan(0.31)
    dist = 0.0
    for k in range(8):
        q = np.array([box[k >> i & 1][i] for i in range(3)]) - c
        dist = max(dist, q @ d + max(abs(q @ r) / (th * aspect * 0.94), abs(q @ v) / (th * 0.8)))
    return c + d * dist, r, v, -d, th, U


def _raster(T, view, w, h):
    """which triangle is seen in every pixel (-1: none); large ones exactly, small ones as points"""
    eye, r, v, f, th, _ = view
    rng = np.random.default_rng(1)
    zb = np.full(w * h, np.inf)
    tb = np.full(w * h, -1)
    q = T - eye
    z = q @ f
    ids = np.flatnonzero(z.min(1) > 1)
    z, q = z[ids], q[ids]
    px = (q @ r) / z / (th * w / h) * w / 2 + w / 2
    py = h / 2 - (q @ v) / z / th * h / 2
    area = np.abs((px[:, 1] - px[:, 0]) * (py[:, 2] - py[:, 0]) - (px[:, 2] - px[:, 0]) * (py[:, 1] - py[:, 0])) / 2
    big = area > 400
    for j in np.flatnonzero(big):
        X, Y = px[j], py[j]
        xa, xb = max(0, int(X.min())), min(w, int(X.max()) + 2)
        ya, yb = max(0, int(Y.min())), min(h, int(Y.max()) + 2)
        if xa >= xb or ya >= yb:
            continue
        gx, gy = np.arange(xa, xb) + 0.5, (np.arange(ya, yb) + 0.5)[:, None]
        dt = (X[1] - X[0]) * (Y[2] - Y[0]) - (X[2] - X[0]) * (Y[1] - Y[0])
        b1 = ((gx - X[0]) * (Y[2] - Y[0]) - (X[2] - X[0]) * (gy - Y[0])) / dt
        b2 = ((X[1] - X[0]) * (gy - Y[0]) - (gx - X[0]) * (Y[1] - Y[0])) / dt
        yy, xx = np.nonzero((b1 >= -1e-6) & (b2 >= -1e-6) & (b1 + b2 <= 1 + 1e-6))
        b1, b2 = b1[yy, xx], b2[yy, xx]
        ix, d = (yy + ya) * w + xx + xa, 1 / ((1 - b1 - b2) / z[j, 0] + b1 / z[j, 1] + b2 / z[j, 2])
        g = d < zb[ix]
        zb[ix[g]] = d[g]
        tb[ix[g]] = ids[j]
    small = np.flatnonzero(~big)
    k = np.ceil(area[small] * 7 + 3).astype(int)
    step = np.r_[0, np.cumsum(k)]
    a0 = 0
    while a0 < len(small):
        a1 = max(a0 + 1, int(np.searchsorted(step, step[a0] + 3_000_000)) - 1)
        ti = np.repeat(small[a0:a1], k[a0:a1])
        a0 = a1
        u1, u2 = rng.random(len(ti)), rng.random(len(ti))
        fl = u1 + u2 > 1
        u1[fl], u2[fl] = 1 - u1[fl], 1 - u2[fl]
        u0 = 1 - u1 - u2
        x = np.floor(u0 * px[ti, 0] + u1 * px[ti, 1] + u2 * px[ti, 2]).astype(int)
        y = np.floor(u0 * py[ti, 0] + u1 * py[ti, 1] + u2 * py[ti, 2]).astype(int)
        d = 1 / (u0 / z[ti, 0] + u1 / z[ti, 1] + u2 / z[ti, 2])
        g = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        ix, d, ti = y[g] * w + x[g], d[g], ti[g]
        g = d < zb[ix]
        ix, d, ti = ix[g], d[g], ti[g]
        o = np.argsort(-d)                                   # the nearest is written last
        zb[ix[o]] = d[o]
        tb[ix[o]] = ids[ti[o]]
    return tb


def _seen(job):
    """pixels every part covers in one view from outside"""
    ms, tri, up, box, (yaw, pitch) = job
    T = [ms[k][0][ms[k][1]] @ M[:3] + M[3] for k, M in tri]
    own = np.repeat(np.arange(len(T)), [len(x) for x in T])
    tb = _raster(np.concatenate(T), view_of(up, box, 1.6, yaw, pitch), 1280, 800)
    return np.bincount(own[tb[tb >= 0]], minlength=len(T))


def _poster(ms, parts, SR, SM, SQ, ST, up, box, W=960, H=540):
    """a picture of the first view (JPEG, ~20 KB)"""
    from PIL import Image
    from scipy.spatial.transform import Rotation
    w, h = W * 2, H * 2
    view = view_of(up, box, W / H)
    eye, r, v, f, th, U = view
    e1 = np.cross(U, [1, 0, 0] if abs(U[0]) < 0.9 else [0, 1, 0])
    e1 /= np.linalg.norm(e1)
    sun = U + 0.55 * e1 + 0.35 * np.cross(U, e1)
    sun /= np.linalg.norm(sun)
    fr = len(SR) // 2
    todo = [(p[1], p[2], np.asarray(p[3]).reshape(4, 3)[:3].T, np.asarray(p[3]).reshape(4, 3)[3]) for p in parts]
    for s in range(SR.shape[1] if len(SR) else 0):
        if SR[fr, s] >= 0:
            todo.append((int(SR[fr, s]), int(SM[fr, s]), Rotation.from_quat(SQ[fr, s] / 32767).as_matrix(), ST[fr, s]))
    todo = [x for x in todo if x[0] in ms and len(ms[x[0]][1])]
    T = np.concatenate([ms[k][0][ms[k][1]] @ R.T + t for k, _, R, t in todo])
    cols = np.array([[int(m[3][i:i + 2], 16) / 255 for i in (1, 3, 5)] for m in MATS + [FLOOR]])
    col = np.repeat(cols[[x[1] for x in todo]], [len(ms[x[0]][1]) for x in todo], axis=0)
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-12)[:, None]
    n *= np.where(np.einsum("ij,ij->i", n, eye - T[:, 0]) < 0, -1, 1)[:, None]
    c = np.clip(col * 0.96 * (0.66 + 0.14 * (n @ U) + 0.28 * np.maximum(n @ sun, 0))[:, None], 0, 1)
    ry = (0.5 - (np.arange(h) + 0.5) / h) * 2 * th           # floor below the horizon, sky above
    below = (f @ U + ry * (v @ U)) < 0
    img = np.repeat(np.where(below[:, None], [0.863, 0.875, 0.886], [0.859, 0.886, 0.922]), w, axis=0)
    tb = _raster(T, view, w, h)
    img[tb >= 0] = c[tb[tb >= 0]]
    im = Image.fromarray((img.reshape(h, w, 3) * 255).astype(np.uint8)).resize((W, H), Image.LANCZOS)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=62, optimize=True, progressive=True)
    return b.getvalue()


PAGE = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewer", "showcase.html"), encoding="utf-8").read() \
    if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), "viewer", "showcase.html")) else ""


if __name__ == "__main__":
    import sys
    rec = json.load(open(sys.argv[2], encoding="utf-8")) if len(sys.argv) > 2 and sys.argv[2] != "-" else None
    build(sys.argv[1], rec, sys.argv[3] if len(sys.argv) > 3 else None)

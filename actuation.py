"""Which motions are really driven, and by what (actuation propagation).

Mobility (screw theory, mechanism.mobility) says what CAN move.  A part that is kinematically free still
stands still unless something puts energy into it: a door on its hinge, a switch plunger, an idle roller,
a spare bearing are free but nothing turns them.  So every motion found is classified:

1. Sources: joints whose relative motion an actuator itself produces
     * a motor / gear motor / reducer: the rotor (or output shaft) turning in its housing.  The housing is
       a part named like a motor (NEMA 17, 17HS19, YB3 ... 电机, servo, 减速机 ...) that is at least 15 mm
       across; the joint axis must run through its middle, and the turning side must be the small one
       (a motor housing pivoting on its mounting bracket is not a source)
     * a pneumatic / hydraulic / electric cylinder: rod sliding in its barrel
     * a fan impeller in its frame
     * a lead / ball screw with a motor, stepper or coupling on its axis at one end
2. Transmissions the joint model does not contain: roller chains, toothed belts drawn without the belt and
   gear meshes.  Sprockets / pulleys / gears are collected with their axis, plane and radius; two of them
   are linked when the axes are parallel and they lie in one plane (chain, belt) or mesh (gears: axis
   distance = sum of the radii).  A cluster with an element on a motor output passes the power to every body
   in it ("via chain").
3. Propagation through the mechanism's own kinematics (belts that are modelled, lead screws, linkages):
   with the chosen drivers as coordinates, H = G_S G_D^-1 says how fast every source moves when one driver
   moves and the others stand still.  A driver no source moves with (H e_j = 0) is passive: possible, but
   nothing drives it.

Result per driver: {"powered": True / False / None, "by": [...], "via": "...", "conf": 0..1, "why": "..."}.
None = no drive source anywhere in the file (names missing): cannot tell, the old name test decides.
"""
import collections
import re
import numpy as np

MOTOR = re.compile(r"motor|马达|馬達|电机|電機|stepper|步进|步進|\bnema\s*\d|(?<![A-Za-z])\d{2}(?:HS|HD|HM|HY|BYG|STH|BLS|BL)\d|"
                   r"servo|伺服|gear\s*motor|BLDC|spindle|主轴电机|主軸馬達", re.I)
REDUCER = re.compile(r"减速机|減速機|减速器|減速器|reducer|gear\s*box|齿轮箱|齒輪箱|涡轮蜗杆|蝸輪蝸桿|planetary", re.I)
FAN = re.compile(r"(?<![a-z])fan(?![a-z_])|風扇|风扇|blower|鼓風機|鼓风机", re.I)
LINEAR = re.compile(r"cylinder|氣壓缸|气缸|氣缸|致動器|电动缸|電動缸|linear\s*actuator|油压缸|油壓缸", re.I)
CHAINWHEEL = re.compile(r"链轮|鏈輪|sprocket|(?<![0-9A-Za-z])(?:0[4-9]|1[0-6])[AB]-\d{1,3}T", re.I)
PULLEY = re.compile(r"pulley|带轮|帶輪|皮带轮|皮帶輪|同步轮|同步輪|(?<![A-Za-z])GT2|(?<![A-Za-z])HTD|idler", re.I)
GEAR = re.compile(r"齿轮|齒輪|gear(?!\s*(motor|box))|pinion|(?<![0-9])\d{2,3}T_", re.I)
LEADS = re.compile(r"lead\s*screw|leadscrew|ball\s*screw|丝杆|絲桿|丝杠|絲槓|螺桿|螺杆", re.I)
DRIVE_END = re.compile(r"coupl|联轴器|聯軸器|stepper|motor|马达|馬達|电机|電機|servo|伺服|减速|減速|reducer|\bnema", re.I)
HAND = re.compile(r"hand\s*wheel|(?<![A-Za-z])handle|手轮|手輪|knob|旋钮|旋鈕|crank|手柄|把手|拉手", re.I)
POWERED_NAME = re.compile(r"动力滚筒|動力滾筒|动力辊|動力輥|powered\s*roller|driven\s*roller|驱动滚筒|驅動滾筒", re.I)


def _box(L, xs):
    xs = [x for x in xs if L.lo[x][0] < 1e8]
    if not xs:
        return None
    return L.lo[xs].min(0), L.hi[xs].max(0)


def _diag(b):
    return float(np.linalg.norm(b[1] - b[0])) if b is not None else 0.0


def _line_through_box(p, d, lo, hi, shrink=0.15):
    """does the line p + t d pass through the middle part of the box (each side shrunk by `shrink`)?"""
    ext = hi - lo
    lo_, hi_ = lo + shrink * ext, hi - shrink * ext
    t0, t1 = -np.inf, np.inf
    for k in range(3):
        if abs(d[k]) < 1e-9:
            if p[k] < lo_[k] - 1e-6 or p[k] > hi_[k] + 1e-6:
                return False
        else:
            a, b = (lo_[k] - p[k]) / d[k], (hi_[k] - p[k]) / d[k]
            t0, t1 = max(t0, min(a, b)), min(t1, max(a, b))
    return t0 <= t1 + 1e-9


# printed / sheet-metal parts named after the motor they hold
NOT_HOUSING = re.compile(r"mount|plate|bracket|holder|support|cover|guard|cap\b|shield|spacer|upper|lower|clip|grill|"
                         r"支架|座|罩|板|架|蓋|盖|护|護", re.I)


def _housings(L, xs, pat):
    """motor / reducer / fan bodies among xs: named so, not a mount or a plate, and solid (a rotor piece of a
    split motor, a motor plate or a printed motor mount is not)"""
    out = []
    for x in xs:
        if x < len(L.names) and pat.search(str(L.names[x])) and L.lo[x][0] < 1e8 and not NOT_HOUSING.search(str(L.names[x])):
            e = np.sort(L.hi[x] - L.lo[x])
            if pat is FAN:
                ok = e[1] >= 15.0 and e[0] >= 5.0
            else:
                ok = e[0] >= 15.0 and e[0] >= 0.25 * e[2]
            if ok:
                out.append(x)
    return out


def _overlap(lo1, hi1, lo2, hi2, pad=2.0):
    return bool(np.all(lo1 <= hi2 + pad) and np.all(hi1 >= lo2 - pad))


def _on_motor_axis(L, x, p, d):
    """a motor's output turns about the axis of its own shaft / flange boss: the joint axis must be that
    axis (parallel, within a quarter of the housing's width), not just run through the housing"""
    from fasteners import part_axis
    try:
        ax = part_axis(L, x)
    except Exception:
        ax = None
    if ax is None:
        return True                                    # no round faces to tell: the box test alone decides
    dh = np.asarray(ax["d"], float)
    dh = dh / max(np.linalg.norm(dh), 1e-12)
    if abs(dh @ d) < 0.95:
        return False
    w = np.asarray(ax["o"], float) - p
    off = float(np.linalg.norm(w - (w @ d) * d))
    return off < 0.25 * float(np.sort(L.hi[x] - L.lo[x])[1])


NUT = re.compile(r"nut|螺母|螺帽|bushing|block|座", re.I)


def _is_screw(L, x, d):
    """a lead / ball screw lying along d: named so (not its nut), long and slender along the joint axis"""
    nm = str(L.names[x])
    if not LEADS.search(nm) or NUT.search(nm) or L.lo[x][0] > 1e8:
        return False
    e = L.hi[x] - L.lo[x]
    along = float(np.abs(e) @ np.abs(d))
    across = float(np.sort(e)[1])
    return along >= 5.0 * max(across, 1.0)


def _world_axis(m, j):
    return np.asarray(j["p"], float), np.asarray(j["d"], float) / max(np.linalg.norm(j["d"]), 1e-12)


def sources(L, A, m):
    """joints of mechanism m that an actuator drives directly: [(joint index, kind, name, conf)]"""
    N = A["N"]
    G = {g: [x for x in A["groups"].get(g, []) if x < N] for g in m["groups"]}
    box = {g: _box(L, xs) for g, xs in G.items()}
    out = []
    for k, j in enumerate(m["joints"]):
        lab = str(j.get("label", ""))
        if j["kind"] == "P":
            if LINEAR.search(lab):
                out.append((k, "cylinder", lab.split("（")[0][:20], 0.9))
            continue
        if j["kind"] not in ("R", "C", "H"):
            continue
        if j["kind"] == "R" and "rotary actuator" in lab:       # a rack-and-pinion unit turning its output
            out.append((k, "cylinder", lab.split("（")[-1].rstrip("）")[:24], 0.9))
            continue
        p, d = _world_axis(m, j)
        found = None
        screw_side = any(_is_screw(L, x, d) for g in (j["g1"], j["g2"]) for x in G.get(g, [])) and j["kind"] != "H"
        for gh, go in ((j["g1"], j["g2"]), (j["g2"], j["g1"])):
            if screw_side or box.get(go) is None:
                break
            for pat, kind, conf in ((MOTOR, "motor", 0.95), (REDUCER, "motor", 0.9), (FAN, "fan", 0.85)):
                hs = [x for x in _housings(L, G.get(gh, []), pat) if _line_through_box(p, d, L.lo[x], L.hi[x])
                      and (pat is not MOTOR or _on_motor_axis(L, x, p, d))]
                # the turning side sits in / on the housing: a rotor or output shaft reaches into it, a fan
                # impeller lies inside its frame
                if pat is FAN:
                    hs = [x for x in hs if np.all(box[go][0] >= L.lo[x] - 2.0) and np.all(box[go][1] <= L.hi[x] + 2.0)]
                else:
                    hs = [x for x in hs if _overlap(box[go][0], box[go][1], L.lo[x], L.hi[x])]
                if not hs:
                    continue
                # the side turning in the housing is the small one (rotor, shaft, pulley, sprocket); a whole motor
                # pivoting on its bracket is not driven by itself
                if _diag(box[go]) < _diag(box.get(gh)) and not _housings(L, G.get(go, []), pat):
                    found = (k, kind, str(L.names[hs[0]]).split("_默认")[0][:30], conf)
                    break
            if found:
                break
        if found is None and screw_side:
            # a lead / ball screw turned by a motor (or through a coupling) sitting on its axis at one end
            for gs, gf in ((j["g1"], j["g2"]), (j["g2"], j["g1"])):
                scr = [x for x in G.get(gs, []) if _is_screw(L, x, d)]
                if not scr:
                    continue
                a = [((L.lo[x] + L.hi[x]) / 2 - p) @ d for x in scr]
                half = max(float(np.max(np.abs(np.asarray(L.hi[x] - L.lo[x]) @ np.abs(d)))) / 2 for x in scr)
                a0, a1 = min(a) - half - 150.0, max(a) + half + 150.0
                hand = None
                for x in range(N):
                    nm = str(L.names[x])
                    if L.lo[x][0] > 1e8 or x in scr:
                        continue
                    ok_d, ok_h = DRIVE_END.search(nm), HAND.search(nm)
                    if not (ok_d or ok_h):
                        continue
                    c = (L.lo[x] + L.hi[x]) / 2
                    ax = (c - p) @ d
                    if not (a0 <= ax <= a1) or not _line_through_box(p, d, L.lo[x] - 1.0, L.hi[x] + 1.0, shrink=0.0):
                        continue
                    if ok_h:
                        hand = nm
                        continue
                    found = (k, "screw", nm.split("_默认")[0][:30], 0.9)
                    break
                if found is None and hand is None:
                    found = (k, "screw?", "螺桿（未見馬達，推定由馬達驅動）", 0.5)
                if found:
                    break
        if found:
            out.append(found)
    return out


# ------------------------------------------------------------------ transmissions outside the joint model
def _profile_plane(L, i, o, d):
    """axial position (along d, from o) and radius of the widest slice of part i (the sprocket disc of a
    shaft with a sprocket on it)"""
    V = L.mesh[L.inst[i][2]][0] @ L.inst[i][3][:3, :3].T + L.inst[i][3][:3, 3]
    q = V - o
    a = q @ d
    r = np.linalg.norm(q - np.outer(a, d), axis=1)
    if len(r) == 0:
        return 0.0, 0.0
    rm = float(r.max())
    sel = r >= 0.9 * rm
    return float(a[sel].mean()), rm


def transmissions(L, A, mechs, src_by_mech, log=print):
    """bodies driven through chains / belts / gears that the joint model leaves out.
    Returns {group: (source name, via, conf)}."""
    from fasteners import part_axis
    N = A["N"]
    gid = {}
    for g, xs in A["groups"].items():
        for x in xs:
            if x < N:
                gid[x] = g
    rotor = {}                                         # bodies a motor turns directly -> source name
    for mi, m in enumerate(mechs):
        for k, kind, name, conf in src_by_mech.get(mi, []):
            if kind in ("motor", "screw"):
                j = m["joints"][k]
                for g in (j["g1"], j["g2"]):
                    xs = [x for x in A["groups"].get(g, []) if x < N]
                    if not _housings(L, xs, MOTOR) and not _housings(L, xs, REDUCER):
                        rotor[g] = (name, conf)
    allx = list(range(N))
    housings = sorted(set(_housings(L, allx, REDUCER)) | set(_housings(L, allx, MOTOR)))
    el = []
    for i in range(N):
        nm = str(L.names[i])
        if L.lo[i][0] > 1e8:
            continue
        fam = "chain" if CHAINWHEEL.search(nm) else ("belt" if PULLEY.search(nm) else ("gear" if GEAR.search(nm) else None))
        if fam is None:
            continue
        ax = part_axis(L, i)
        if ax is None:
            continue
        d = np.asarray(ax["d"], float)
        d = d / np.linalg.norm(d)
        k = int(np.argmax(np.abs(d)))
        if d[k] < 0:
            d = -d                                      # one sign per direction, so planes compare
        o = np.asarray(ax["o"], float)
        a, rm = _profile_plane(L, i, o, d)
        c = o + a * d                                   # centre of the disc
        el.append(dict(i=i, g=gid.get(i), fam=fam, d=d, c=c, plane=float(c @ d), r=rm))
    if not el:
        return {}
    # which elements sit on a motor output: on a rotor body, or touching a motor / reducer housing with
    # their axis through it
    srcel = {}
    # a motor drawn only as its pinion / shaft piece (an extruder's pancake stepper): a gear touching it is on
    # the motor output
    pinions = [x for x in range(N) if L.lo[x][0] < 1e8 and MOTOR.search(str(L.names[x])) and not NOT_HOUSING.search(str(L.names[x]))
               and float(np.max(L.hi[x] - L.lo[x])) < 15.0]
    for e in el:
        if e["g"] in rotor:
            srcel[e["i"]] = rotor[e["g"]]
            continue
        if e["fam"] == "gear":
            pin = [x for x in pinions if _overlap(L.lo[e["i"]], L.hi[e["i"]], L.lo[x], L.hi[x], 1.0)]
            if pin:
                srcel[e["i"]] = (str(L.names[pin[0]]).split("_默认")[0][:30], 0.8)
                continue
        for h in housings:
            if np.all(L.lo[e["i"]] <= L.hi[h] + 2.0) and np.all(L.hi[e["i"]] >= L.lo[h] - 2.0) and \
                    _line_through_box(e["c"], e["d"], L.lo[h] - 2.0, L.hi[h] + 2.0, shrink=0.0):
                srcel[e["i"]] = (str(L.names[h]).split("_默认")[0][:30], 0.85)
                break
    n = len(el)
    par = list(range(n))

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    D = np.array([e["d"] for e in el])
    C = np.array([e["c"] for e in el])
    P = np.array([e["plane"] for e in el])
    R = np.array([e["r"] for e in el])
    fam = np.array([e["fam"] for e in el])
    for a_ in range(n):
        par_ok = np.abs(D[a_ + 1:] @ D[a_]) > 0.996
        if not par_ok.any():
            continue
        b_ = np.nonzero(par_ok)[0] + a_ + 1
        w = C[b_] - C[a_]
        dist = np.linalg.norm(w - np.outer(w @ D[a_], D[a_]), axis=1)          # between the axes
        same = fam[b_] == fam[a_]
        coplane = np.abs(P[b_] - P[a_]) < 10.0
        if fam[a_] == "gear":
            ok = same & coplane & (dist > 0.6 * (R[b_] + R[a_])) & (dist < 1.15 * (R[b_] + R[a_]))
        else:
            ok = same & coplane & (dist > 1.0) & (dist < 2000.0)
        for b in b_[ok]:
            ra, rb = f(a_), f(int(b))
            if ra != rb:
                par[ra] = rb
    cl = collections.defaultdict(list)
    for k in range(n):
        cl[f(k)].append(k)
    out = {}
    via_name = {"chain": "鏈條", "belt": "皮帶", "gear": "齒輪"}
    nsrc = 0
    for ks in cl.values():
        src = [srcel[el[k]["i"]] for k in ks if el[k]["i"] in srcel]
        if not src or len(ks) < 2:
            continue
        nsrc += 1
        name, conf = max(src, key=lambda s: s[1])
        for k in ks:
            g = el[k]["g"]
            v = (name, via_name[el[k]["fam"]], round(0.85 * conf, 2))
            out[("i", int(el[k]["i"]))] = v               # the element itself (a single-part powered roller)
            if g is not None and g not in rotor:
                out[g] = v
    if out:
        log(f"傳動（鏈條／皮帶／齒輪）：{nsrc} 組，帶動 {sum(1 for k in out if not isinstance(k, tuple))} 個轉動件")
    return out


# ------------------------------------------------------------------ propagation through the mechanism
def classify(L, A, mechs, plan, log=print):
    """{(mi, di): drive} for every driver of every mechanism (see the module text)"""
    from simulate import joint_rate
    src = {}
    for mi, m in enumerate(mechs):
        try:
            s = sources(L, A, m)
        except Exception as e:
            log(f"drive sources skipped in mechanism {mi}: {e!r}"[:160])
            s = []
        if s:
            src[mi] = s
    try:
        trans = transmissions(L, A, mechs, src, log)
    except Exception as e:
        log(f"transmissions skipped: {e!r}"[:160])
        trans = {}
    any_src = bool(src) or bool(trans)
    out = {}
    nsrc = sum(len(v) for v in src.values())
    for mi, m in enumerate(mechs):
        null, drivers = plan.get(mi, ([], []))
        if not len(null) or not drivers:
            continue
        idx = {g: k for k, g in enumerate(m["groups"])}
        p0 = {g: (np.eye(3), np.zeros(3)) for g in m["groups"]}
        rows, info = [], []
        for k, kind, name, conf in src.get(mi, []):
            rows.append([joint_rate(m["joints"][k], v, idx, p0) for v in null])
            info.append((name, {"motor": "馬達直接驅動", "cylinder": "氣缸／致動器", "fan": "風扇馬達",
                                "screw": "馬達→螺桿", "screw?": "螺桿（推定）"}[kind], conf, k, False))
        # bodies driven through a chain / belt / gear: the joint they turn on becomes a source
        for k, j in enumerate(m["joints"]):
            if j["kind"] not in ("R", "C"):
                continue
            for g in (j["g1"], j["g2"]):
                if g in trans and g != m["ground"]:
                    name, via, conf = trans[g]
                    rows.append([joint_rate(j, v, idx, p0) for v in null])
                    info.append((name, f"馬達→{via}", conf, k, True))
                    break
        # a belt modelled with its pulleys and carriage but whose motor is not in the file (only the pulley on
        # a bare shaft, as a printer's A/B steppers often are): like a lead screw without a motor, a toothed
        # belt is there to be driven, so its pulleys count as presumed sources
        srcj = {k for k, _, _, _ in src.get(mi, [])}
        for ch in (m.get("belts") or []):
            gs = {s_[0] for sp in ch for s_ in (sp[0], sp[1])} - {m["ground"]}
            js = [k for k, j in enumerate(m["joints"]) if j["kind"] == "R" and (j["g1"] in gs or j["g2"] in gs)]
            carries = any(j["kind"] in ("P", "C") and (j["g1"] in gs or j["g2"] in gs) for j in m["joints"])
            if not js or not carries or any(k in srcj for k in js):
                continue                                # (a belt only linking pulleys is driven by what turns them)
            for k in js:
                rows.append([joint_rate(m["joints"][k], v, idx, p0) for v in null])
                info.append(("皮帶（未見馬達，推定由馬達驅動）", "馬達→皮帶（推定）", 0.5, k, True))
            any_src = True
        GD = np.array([[joint_rate(m["joints"][d], v, idx, p0) for v in null] for d in drivers])
        for c, di in enumerate(drivers):
            j = m["joints"][di]
            side = [g for g in (j["g1"], j["g2"]) if g != m["ground"]] or [j["g1"], j["g2"]]
            if len(side) == 2:                          # the smaller body is the one that moves
                side = [min(side, key=lambda g: len(A["groups"].get(g, [])))]
            names = [L.names[x] for g in side for x in A["groups"].get(g, []) if x < A["N"]]
            if not any_src:
                out[(mi, di)] = {"powered": None, "by": [], "via": "", "conf": 0.0,
                                 "why": "整個檔案找不到馬達／氣缸等驅動源（零件名稱不足），無法判斷是否有動力"}
                continue
            if not rows:
                out[(mi, di)] = {"powered": False, "by": [], "via": "", "conf": 0.7,
                                 "why": "這組機構沒有任何驅動源（馬達、氣缸、鏈條／皮帶傳動都沒有連到它）：幾何上可動，但不會自己動"}
                continue
            try:
                e = np.zeros(len(drivers))
                e[c] = 1.0
                # motion: this driver alone (least norm: fewer drivers than motions when a body only spins
                # on its axis, which nobody drives)
                cvec = np.linalg.lstsq(GD, e, rcond=None)[0]
                h = np.asarray(rows) @ cvec
            except np.linalg.LinAlgError:
                h = np.zeros(len(rows))
            scale = np.abs(h).max() if len(h) else 0.0
            hit = [q for q in range(len(rows)) if abs(h[q]) > 1e-6 * max(1.0, scale) and abs(h[q]) > 1e-9]
            if hit:
                best = max(hit, key=lambda q: info[q][2])
                by = sorted({info[q][0] for q in hit})[:4]
                direct = any(info[q][3] == di and not info[q][4] for q in hit)
                via = info[best][1]
                if not direct and via == "馬達直接驅動":
                    # the motor turns something else that moves this joint: say through what
                    via = ("馬達→螺桿" if j["kind"] == "H" else "馬達→皮帶" if m.get("belts") else "馬達→傳動機構")
                out[(mi, di)] = {"powered": True, "by": by, "via": "本身就是驅動軸" if direct else via,
                                 "conf": float(info[best][2]),
                                 "why": f"由 {info[best][0]} 帶動（{'本身就是驅動軸' if direct else via}）"}
            else:
                hand = any(HAND.search(str(n)) for n in names)
                out[(mi, di)] = {"powered": False, "by": [], "via": "", "conf": 0.8,
                                 "why": ("有把手／手輪，屬手動" if hand else
                                         "可動，但驅動源（馬達、氣缸、鏈條／皮帶）不經過它：沒有外力時不會動")}
    npow = sum(1 for v in out.values() if v["powered"])
    log(f"驅動源 {nsrc} 個；{len(out)} 個可動自由度中 {npow} 個有動力，{sum(1 for v in out.values() if v['powered'] is False)} 個無動力（被動）")
    return out, trans

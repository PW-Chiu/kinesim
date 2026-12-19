"""Contacts -> design-intent rules -> rigid groups -> joints -> mechanisms with mobility."""
import collections
import pickle
import sys
import numpy as np
from scipy.spatial import cKDTree
from kinesim import screw_dof
from layout import Layout
import re
from mechanism import UF, FASTENER, BEARING, mobility
import fasteners
import multibody
import cams
import cylinders

CYL_BARREL = re.compile(r"(SC\d+X\d+_c|SC\d+X\d+(?!.*_r)|_SC\d+X\d+_c)", re.I)
_MOTOR_NAME = re.compile(r"motor|马达|馬達|电机|電機|stepper|步进|步進|servo|伺服", re.I)
# a rotary actuator: a rack-and-pinion (or vane) unit turning an output flange; Festo DRRD / DSM / DRVS / DSR,
# SMC CRB / CRA / CRQ / MSQ / CDRA, AirTAC HRQ / ACK / RTM, CKD RRC / GRC
ROTARY = re.compile(r"rack\s*(?:and|&|-)?\s*pinion|rotary\s*(?:actuator|cylinder|table)|旋轉缸|旋转缸|回轉缸|回转缸|迴轉缸|"
                    r"擺動氣缸|摆动气缸|旋轉氣缸|旋转气缸|(?<![A-Z0-9])(?:DRRD|DSM|DRVS|DSR|CRB[12]|CRA1|CRQ2|MSQ[AB]|CDRA1|HRQ|ACK|RTM|RRC|GRC)[-_ ]?\d", re.I)
CYL_ROD = re.compile(r"-rod|_r$|\)_r|[-_]KS\)|_\(K\)", re.I)   # KS / K: Festo Kolbenstange (piston rod)
DEBUG_ES = False
SLIDE_HINT = re.compile(r"导轨|導軌|滑轨|滑軌|滑块|滑塊|guide|slide|rail|linear", re.I)
GUIDED_CYL = re.compile(r"TCL|TC-L|MGP|MGQ|CXS|TN\d|TDA|STM|气缸|氣缸|cylinder", re.I)
# (catalogue codes only as a word of their own: "PCB" of a probe board is no clevis "CB"; its slides
#  became 360-degree pivots of a whole printer carriage, 13 minutes of sweeping each)
CLEVIS = re.compile(r"(?<![A-Za-z])(?:SC\d|CB\b|CB\(|CA\()|耳环|耳環|接头|接頭|BITK|鱼眼|魚眼|关节|關節")
SWING = re.compile(r"door|\blid\b|_lid|lid_|hatch|flap|门(?!架|型|式)|門(?!架|型|式)|翻盖|翻蓋|上盖|上蓋", re.I)
CATCH = re.compile(r"latch|maglock|magnet|catch|闩|閂|门扣|門扣|磁吸|磁扣", re.I)
LIN_BEARING = re.compile(r"LM\d+L?UU|LMK\d|LMF\d|LMH\d|直线轴承|直線軸承|linear.?bearing", re.I)
GUIDE_ROD = re.compile(r"(?<![a-z])rod(?![a-z])|_rod|rod_|guide[\s_-]*(?:rod|bar|shaft)|linear[\s_-]*(?:rod|shaft)|光轴|光軸|导杆|導桿|导向轴|導向軸", re.I)
ROD_NOT_GUIDE = re.compile(r"piston|rod[\s_-]*end|tie[\s_-]*rod|connecting|push[\s_-]*rod|活塞|拉杆|拉桿|连杆|連桿", re.I)
GUIDE = re.compile(r"导杆|導桿|导向轴|直线轴承|直線軸承|LM|guide|导轨|導軌")
# electronic components (KiCad / ECAD exports): soldered, never a mechanism
ELEC = re.compile(r"^(?:R|C|L|D|LED)_?(?:0201|0402|0603|0805|1206|1210|2010|2512)\b|(?<![A-Za-z])(?:SOT|SOD|DO|SMA|SMB|SMC|TO)-?\d{2,3}"
                  r"|SOIC|SSOP|TSSOP|MSOP|[QT]?QFN|[LT]QFP|BGA|(?<![A-Za-z])SO-?\d{1,2}\b|pin[\s_-]*header|header[\s_-]*\d|^header"
                  r"|(?<![A-Za-z])XH[\s_-]?2[._]?54|(?<![A-Za-z])JST|dupont|(?<![A-Za-z])IDC-?\d|(?<![A-Za-z])KF\d{3}"
                  r"|terminal[\s_-]*block|crystal|capacitor|resistor|inductor|mosfet|电容|電容|电阻|電阻|排针|排針", re.I)
EPIN = re.compile(r"^pin[_ ]?\d+$", re.I)          # a bare "pin_12": a connector pin only when it sits in electronics
BOARD = re.compile(r"(?<![A-Za-z])(?:board|pcb|pcba)(?![A-Za-z])|電路板|电路板", re.I)
WORKPIECE = re.compile(r"桶(?!轮)|barrel|drum|工件")
# belts, cables, hoses: they bend, so what they touch tells nothing about how rigid parts are held
LEAD = re.compile(r"lead\s*screw|leadscrew|ball\s*screw|丝杆|絲桿|丝杠|絲槓|滚珠丝杠|滾珠螺桿|梯形丝杆|梯形絲桿", re.I)
LEAD_RE = LEAD                 # (analyze() has a local LEAD of its own further down)
FLEX = re.compile(r"belt(?!.*(?:lock|clamp|holder|tension|grip|anchor|guard|cover|bracket|mount|tooth|teeth))|cable(?!.*(anchor|cover|bridge|frame|clip|mount))|wire(?!.*(anchor|cover|clip|mount))|harness|"
                  r"tube(?!.*(holder|jig|clamp))|hose|皮帶|皮带|線束|线束|軟管|软管|同步带|同步帶|"
                  r"chain\s*link|(?:un)?fixed\s*end|drag.?chain|cable.?chain|拖鏈|拖链|坦克鏈|坦克链|"
                  r"spring|弹簧|彈簧", re.I)
MOTION_HINT = re.compile(r"轴(?!承座)|軸|销|銷|耳环|耳環|接头|接頭|翻转|翻轉|铰|鉸|摆|擺|rod|_r$|SC\d|CB|CA\(|Y接头|移栽|叉车")

MAXPTS = 3000


def load(stepdir):
    mesh = pickle.load(open(f"{stepdir}/meshes.pkl", "rb"))
    leaves = pickle.load(open(f"{stepdir}/leaves.pkl", "rb"))
    names, res = pickle.load(open(f"{stepdir}/contacts.pkl", "rb"))
    L = Layout(mesh, leaves)
    import fused                                  # parts drawn fused that a cylinder has to move apart
    fused.apply(stepdir, L, res, log=lambda *a: None)
    return L, res


def world_cyls(L, i):
    p, n, r, M = L.inst[i]
    R, t = M[:3, :3], M[:3, 3]
    out = []
    for f in L.mesh[r][2]:
        if f["kind"] == "cylinder":
            out.append((R @ f["o"] + t, R @ f["ez"], f["r"]))
    return out


def dedupe_revolutes(joints):
    """R13 (generic): parallel duplicate revolutes between the same two bodies -> keep the exact-axis one"""
    def is_exact(j):
        return j.get("exact") or j["label"].startswith(("推定", "軸承"))
    bypair = collections.defaultdict(list)
    for j in joints:
        bypair[frozenset((j["g1"], j["g2"]))].append(j)
    keep = []
    for lst in bypair.values():
        rs = [j for j in lst if j["kind"] == "R"]
        others = [j for j in lst if j["kind"] != "R"]
        chosen = []
        for j in sorted(rs, key=lambda j: not is_exact(j)):
            dup = [c_ for c_ in chosen if abs(c_["d"] @ j["d"]) > np.cos(np.radians(2)) and
                   np.linalg.norm(np.cross(j["p"] - c_["p"], c_["d"])) < 25.0]
            if not dup:
                chosen.append(j)
        keep += others + chosen
    return keep


def hinge_movers(L, N, uf, U, contacts, designed, res, log):
    """Which side of each designed pivot moves, and what moves with it.

    The smaller side of a pivot is the mover.  Pivots on one axis form a hinge line; whatever links their
    movers (hinge leaf - tape - door panel - tape - hinge leaf) must swing as one body, so it is fused to
    them now.  Without this the closed door, which also touches the frame all round, would be taken as
    bolted to the frame.  Returns the mover nodes."""
    def gsize(g):
        xs = [x for x in range(N) if uf.f(x) == g]
        return (len(xs), float(np.linalg.norm(L.hi[xs].max(0) - L.lo[xs].min(0))) if xs else 0.0)
    # the side nearer a part named door / lid swings: a hinge arm screwed to the door, not the flanged
    # bearing pressed in the frame's hinge base (as single parts both look small)
    nbr = collections.defaultdict(set)
    for a, b, P, Nn, key in contacts:
        if len(key) < 3:
            nbr[a].add(b)
            nbr[b].add(a)
    names_ = L.names

    def hops(start, avoid, cap=4):
        seen, fr = {start, avoid}, [start]
        for h in range(cap + 1):
            # (a hinge named after the door, "door_hinge", is no door: both its halves carry that name)
            if any(x < N and SWING.search(names_[x]) and not fasteners.HINGE.search(names_[x]) for x in fr):
                return h
            fr = [y for x in fr for y in nbr[x] if y not in seen and not seen.add(y)]
        return cap + 1
    seeds = []                                       # (mover node, base node, o, d)
    for a, b, o, d in designed:
        sa, sb = gsize(uf.f(a)), gsize(uf.f(b))
        ha, hb = hops(a, b), hops(b, a)
        if ha != hb:
            mv, bs = (a, b) if ha < hb else (b, a)
        elif (sa[0] > 1) != (sb[0] > 1):             # the side already bolted to other parts is the base
            mv, bs = (b, a) if sa[0] > 1 else (a, b)
        else:
            mv, bs = (a, b) if sa[1] <= sb[1] else (b, a)
        seeds.append((mv, bs, o, d))
    lines = []
    for sd in seeds:
        for ln in lines:
            o0, d0 = ln[0][2], ln[0][3]
            if abs(sd[3] @ d0) > np.cos(np.radians(1)) and np.linalg.norm(np.cross(sd[2] - o0, d0)) < 1.0:
                ln.append(sd)
                break
        else:
            lines.append([sd])
    adj = collections.defaultdict(set)
    rigid = collections.defaultdict(set)             # neighbours held with no freedom at all (a mounting)
    for a, b, P, Nn, key in contacts:
        ga, gb = uf.f(a), uf.f(b)
        if ga != gb and len(key) < 3:
            adj[ga].add(gb)
            adj[gb].add(ga)
            if not res[key].get("prims"):
                rigid[a].add(gb)                      # keyed by the part itself, not by its (maybe huge) group
                rigid[b].add(ga)
    fused = 0
    for ln in lines:
        if len(ln) < 2:
            continue
        mov = [uf.f(sd[0]) for sd in ln]
        base = {uf.f(sd[1]) for sd in ln}
        base |= {o for sd in ln for o in rigid[sd[1]]} - set(mov)      # and what the fixed halves are mounted on
        src = mov[0]
        # the link runs through the door's own few parts (leaf - tape - panel), never through the frame
        # (a closed door touches the frame all round: going through it fused the whole door to the frame)
        gcount = collections.Counter(uf.f(x) for x in range(N))
        prev, q = {src: None}, collections.deque([(src, 0)])
        while q:
            g, h = q.popleft()
            if h >= 5:
                continue
            for o in adj[g]:
                if o not in prev and o not in base and (o in mov or gcount[o] <= 30):
                    prev[o] = g
                    q.append((o, h + 1))
        for tgt in mov[1:]:
            g = tgt if tgt in prev else None
            while g is not None and prev[g] is not None:
                fused += U("R14 hinge line", g, prev[g])
                g = prev[g]
    # a small fixed half (the flanged bearing a hinge arm turns on) sits in the hinge base: it is part of it,
    # not a third body spinning between the two
    mv_g = {uf.f(sd[0]) for sd in seeds}
    for sd in seeds:
        bs = sd[1]
        if bs >= N or uf.f(bs) in mv_g or np.linalg.norm(L.hi[bs] - L.lo[bs]) > 40 or \
                sum(1 for x in range(N) if uf.f(x) == uf.f(bs)) > 1:
            continue
        hold = [o for o in nbr[bs] if uf.f(o) not in mv_g and o < N and not fasteners.SCREW.search(names_[o])]
        if hold:
            fused += U("R14 hinge base", bs, max(hold, key=lambda o: np.linalg.norm(L.hi[o] - L.lo[o])))
    log(f"designed pivots {len(designed)} in {len(lines)} lines; parts fused along hinge lines {fused}")
    hinge_movers.bases = {sd[1] for sd in seeds}
    hinge_movers.lines = [[sd[0] for sd in ln] for ln in lines]      # the movers of each hinge line
    return {sd[0] for sd in seeds}


def lead_of(text, default=8.0):
    """lead (mm per turn) from a lead screw / ball screw name: T8x8, Tr8x2, TR16*4, SFU1605 (5), 8mm lead"""
    m_ = re.search(r"\bT[Rr]?\s?\d{1,2}\s?[xX×*]\s?(\d{1,2}(?:\.\d+)?)", text)
    if m_:
        return float(m_.group(1))
    m_ = re.search(r"\bSF[UIKSE]?\s?\d{2}(\d{2})", text, re.I)
    if m_:
        return float(m_.group(1))
    m_ = re.search(r"(?:lead|導程|导程)\s*[:=]?\s*(\d{1,2}(?:\.\d+)?)|(\d{1,2}(?:\.\d+)?)\s*mm\s*lead", text, re.I)
    if m_:
        return float(m_.group(1) or m_.group(2))
    return default


def _pt_tri_np(P, T, cap=np.inf):
    """smallest distance from points P (n,3) to triangles T (m,3,3); exact when below cap, otherwise
    some value >= cap (the callers only ask whether something is closer than their limit).  Only the
    point-triangle pairs whose box distance is under cap are measured: all 150 x 1500 of them for every
    candidate part took most of this step on a printer (3 of its 4 minutes)."""
    lo_t, hi_t = T.min(1), T.max(1)
    gap = np.maximum(np.maximum(lo_t[None] - P[:, None], P[:, None] - hi_t[None]), 0.0)
    pi, ti = np.nonzero((gap * gap).sum(2) < cap * cap)
    if not len(pi):
        return np.inf
    q = P[pi]
    A_, B_, C_ = T[ti, 0], T[ti, 1], T[ti, 2]
    best = np.inf
    n_ = np.cross(B_ - A_, C_ - A_)
    nn = np.linalg.norm(n_, axis=1)
    ok = nn > 1e-12
    if ok.any():
        qo, Ao, Bo, Co = q[ok], A_[ok], B_[ok], C_[ok]
        nu = n_[ok] / nn[ok, None]
        dpl = ((qo - Ao) * nu).sum(1)                        # signed plane distance
        pr = qo - dpl[:, None] * nu

        def side(a, b):
            return (np.cross(b - a, pr - a) * nu).sum(1)
        s1, s2, s3 = side(Ao, Bo), side(Bo, Co), side(Co, Ao)
        ins = ((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))
        if ins.any():
            best = min(best, float(np.abs(dpl)[ins].min()))
    for a, b in ((A_, B_), (B_, C_), (C_, A_)):              # edges
        e = b - a
        t = np.clip(((q - a) * e).sum(1) / np.maximum((e * e).sum(1), 1e-12), 0, 1)
        best = min(best, float(np.linalg.norm(q - (a + t[:, None] * e), axis=1).min()))
    return best


def pt_tri(P, T, cap=np.inf):
    """_pt_tri_np, from Rust when available (rust/ks_core/src/cams.rs: the same number)"""
    try:
        import native
        nat = native.core
    except Exception:
        nat = None
    if nat is not None and hasattr(nat, "pt_tri") and P.dtype == np.float64 and T.dtype == np.float64 \
            and P.ndim == 2 and T.ndim == 3:
        return nat.pt_tri(P, T, float(cap))
    return _pt_tri_np(P, T, cap)


def analyze(L, res, log=print, overrides=None):
    N = len(L.inst)
    names = L.names
    # ---------------- bearing split: inner / outer virtual bodies
    bear = {}
    for i, n in enumerate(names):
        if BEARING.search(n):
            cy = world_cyls(L, i)
            if not cy:
                continue
            o, d, _ = max(cy, key=lambda c: c[2])
            rs = [c[2] for c in cy if abs(abs(c[1] @ d) - 1) < 1e-6]
            bear[i] = {"o": o, "d": d, "mid": (min(rs) + max(rs)) / 2, "rout": max(rs), "outer": N + len(bear)}
    NN = N + len(bear)
    node_name = names + [names[i] + "(外圈)" for i in bear]

    def radial(P, b):
        q = P - b["o"]
        return np.linalg.norm(q - np.outer(q @ b["d"], b["d"]), axis=1)

    # a rotary actuator's output: a part lying flat on a rotary actuator, centred on the axis about which that
    # contact lets it turn (a gripper on a rack-and-pinion unit).  The contact is taken out of the rules (they
    # would bolt the face down, or ride it along with a rod end) and becomes the actuator's driven revolute
    rot_out = []
    for (i, j), c in list(res.items()):
        if i >= N or j >= N:
            continue
        for a_, b_ in ((i, j), (j, i)):
            da_ = float(np.linalg.norm(L.hi[a_] - L.lo[a_]))
            db_ = float(np.linalg.norm(L.hi[b_] - L.lo[b_]))
            if not ROTARY.search(names[a_]) or ROTARY.search(names[b_]) or da_ > 300.0 or db_ > 1.5 * da_                     or WORKPIECE.search(names[b_]) or FASTENER.search(names[b_]) or CYL_ROD.search(names[b_]):
                continue
            rots = [p_ for p_ in c.get("prims", []) if p_["type"] == "rot"]
            if len(c.get("prims", [])) != 3 or len(rots) != 1:          # a face resting flat: planar
                continue
            o_, d_ = np.asarray(rots[0]["point"], float), np.asarray(rots[0]["axis"], float)
            cb = (L.lo[b_] + L.hi[b_]) / 2
            if np.linalg.norm(np.cross(cb - o_, d_)) > 0.15 * db_:     # the output sits on the axis
                continue
            rot_out.append((a_, b_, o_, d_ / np.linalg.norm(d_)))
            break
    if rot_out:
        drop_ = {(a_, b_) for a_, b_, _, _ in rot_out} | {(b_, a_) for a_, b_, _, _ in rot_out}
        res = {k: v for k, v in res.items() if k not in drop_}
        log(f"rotary actuator outputs: {[(names[a_][:24], names[b_][:24]) for a_, b_, _, _ in rot_out]}")
    rot_side = {b_ for _, b_, _, _ in rot_out}

    contacts = []          # (a, b, P, N, pairkey)
    for (i, j), c in res.items():
        P = np.vstack([c["P"], c["Pb"]])
        Nn = np.vstack([c["N"], -c["Nb"]])
        parts = [(i, j, np.ones(len(P), bool))]
        for side, other in ((i, j), (j, i)):
            if side in bear:
                b = bear[side]
                outer = radial(P, b) > b["mid"]
                new = []
                for a_, b_, m in parts:
                    for sel, node in ((m & ~outer, side), (m & outer, b["outer"])):
                        if sel.sum() >= 6:
                            new.append((node if a_ == side else a_, node if b_ == side else b_, sel))
                parts = new
        for a_, b_, m in parts:
            contacts.append((a_, b_, P[m], Nn[m], (i, j)))
    contacts = [c for c in contacts if not (WORKPIECE.search(node_name[c[0]]) or WORKPIECE.search(node_name[c[1]]))]
    flex = {x for x in range(NN) if FLEX.search(node_name[x])}
    if flex:
        contacts = [c for c in contacts if c[0] not in flex and c[1] not in flex]
    log(f"contacts {len(contacts)}  bearings split {len(bear)}  (workpieces excluded)")
    # cam and follower touch along a line: taken out here (as found it reads as resting faces, and R8 bolted
    # the follower to the cam); it becomes a cam joint once the bodies are known (end of analyze)
    cam_pairs, contacts = cams.find(L, res, contacts, N, world_cyls, log=log)

    baxes0 = [(b["o"], b["d"], b["rout"]) for b in bear.values()]

    flen_cache = {}

    def face_len(r_):
        """length along its axis of every cylindrical face of rep r_"""
        if r_ not in flen_cache:
            V_, F_, info_ = L.mesh[r_][0], L.mesh[r_][1], L.mesh[r_][2]
            tf = L.tri_face[r_]
            out_ = {}
            for fi, f in enumerate(info_):
                if f["kind"] == "cylinder" and not f["sense"]:
                    k_ = np.nonzero(tf == fi)[0]
                    if len(k_):
                        h_ = V_[F_[k_].ravel()] @ np.asarray(f["ez"], float)
                        out_[fi] = float(h_.max() - h_.min())
            flen_cache[r_] = out_
        return flen_cache[r_]

    def holes(i):
        """holes of part i.  Long thin round grooves (radius <= 2.5 mm, length > 6 x radius and > 15 mm: the
        ball grooves of a linear guide's rail and carriage) are not bolt holes and are left out"""
        p_, n_, r_, M_ = L.inst[i]
        R_, t_ = M_[:3, :3], M_[:3, 3]
        fl = face_len(r_)
        return [(R_ @ f["o"] + t_, R_ @ f["ez"], f["r"]) for fi, f in enumerate(L.mesh[r_][2])
                if f["kind"] == "cylinder" and not f["sense"]
                and not (f["r"] <= 2.5 and fl.get(fi, 0.0) > 6 * f["r"] and fl.get(fi, 0.0) > 15.0)]
    # generic missing-pin candidates: two touching parts with coaxial holes of the same size
    pin_cands = []
    pin_by_pair = {}
    hcache = {}
    for (i, k) in res:
        if WORKPIECE.search(names[i]) or WORKPIECE.search(names[k]):
            continue
        hi_ = hcache.setdefault(i, holes(i))
        hk_ = hcache.setdefault(k, holes(k))
        if not hi_ or not hk_:
            continue
        Oa = np.array([h[0] for h in hi_]); Da = np.array([h[1] for h in hi_]); Ra = np.array([h[2] for h in hi_])
        Ob = np.array([h[0] for h in hk_]); Db = np.array([h[1] for h in hk_]); Rb = np.array([h[2] for h in hk_])
        par = np.abs(Da @ Db.T) > np.cos(np.radians(1))
        off = np.linalg.norm(np.cross(Ob[None] - Oa[:, None], Da[:, None]), axis=2) < 0.5
        rr = np.abs(Ra[:, None] - Rb[None]) < 0.25 * np.maximum(Ra[:, None], Rb[None])
        mine = pin_by_pair.setdefault((i, k), [])
        for x, y in zip(*np.nonzero(par & off & rr)):        # same order as the original double loop
            oa, da, ra = hi_[x]
            if not any(np.linalg.norm(np.cross(c_[0] - oa, da)) < 0.5 for c_ in mine):
                c_ = (oa, da, ra, i, k)
                mine.append(c_)
                pin_cands.append(c_)
    pin_axes = [(o, d, 1.5 * r) for o, d, r, _, _ in pin_cands]     # treated like small bearings for thrust()

    def thrust(P, Nn):
        """planar contact whose normal is parallel to a bearing axis passing through the patch"""
        c = P.mean(0)
        nmean = Nn.mean(0)
        if np.linalg.norm(nmean) < 0.5 * len(Nn) / max(len(Nn), 1):
            nmean = Nn[0]
        nmean = nmean / max(np.linalg.norm(nmean), 1e-12)
        rad = np.linalg.norm(P - c, axis=1).max()
        if TA[0] is None:
            ax = baxes0 + pin_axes
            TA[0] = (np.array([a[0] for a in ax]).reshape(-1, 3), np.array([a[1] for a in ax]).reshape(-1, 3),
                     np.array([a[2] for a in ax], float))
        O_, D_, R_ = TA[0]
        if len(O_) == 0:
            return False
        ok = (np.abs(D_ @ nmean) > np.cos(np.radians(3))) & \
             (np.linalg.norm(np.cross(c - O_, D_), axis=1) < max(rad, 1.0)) & (rad < 2.0 * R_)
        return bool(ok.any())
    TA = [None]
    bolted = [0]
    merge_why = []

    def sibling(i, k):
        """two rigid pieces cut from the same multi-body part (see multibody.py)"""
        if i >= N or k >= N:
            return False
        pi_, pk_ = L.inst[i][0], L.inst[k][0]
        return ("#" in pi_ or "#" in pk_) and pi_.split("#")[0] == pk_.split("#")[0] and \
            np.allclose(L.inst[i][3], L.inst[k][3], atol=1e-6)
    uf = UF(NN)
    merge_log = []
    # ---- the user's corrections for a region they picked in the preview (overrides.json)
    #   free_parts: these parts move against what they are mounted on -> never fused to anything bigger
    #               than themselves (screws, pins, bushings that come with them are fine); how they move is
    #               taken from their round fits only (shaft in hole, pin in slot), flat resting faces ignored
    #   fix_parts:  these parts do not move -> fused to the biggest body they touch
    #   same_body:  lists of parts that form one rigid body
    ov = overrides or {}
    _ids = lambda xs: {int(x) for x in xs if str(x).lstrip("-").isdigit() and 0 <= int(x) < N}
    free_set = _ids(ov.get("free_parts", ()))
    fix_set = _ids(ov.get("fix_parts", ())) - free_set
    same_lists = [sorted(_ids(g)) for g in ov.get("same_body", ()) if isinstance(g, (list, tuple))]
    user_notes = []
    nlo = np.vstack([L.lo[:N], np.zeros((NN - N, 3))]) if NN > N else L.lo[:N].copy()
    nhi = np.vstack([L.hi[:N], np.zeros((NN - N, 3))]) if NN > N else L.hi[:N].copy()
    for i_, b_ in bear.items():
        nlo[b_["outer"]], nhi[b_["outer"]] = L.lo[i_], L.hi[i_]
    gbox = {}                                  # root -> (lo, hi) of the whole group
    free_roots = set(free_set)
    gsize = lambda r: float(np.linalg.norm(gbox[r][1] - gbox[r][0])) if r in gbox else float(np.linalg.norm(nhi[r] - nlo[r]))

    def refused(ra, rb):
        """a merge that would fuse a part the user called movable to something bigger than itself"""
        if not free_roots or (ra in free_roots) == (rb in free_roots):
            return False
        mine, other = (ra, rb) if ra in free_roots else (rb, ra)
        return gsize(other) > gsize(mine)

    def U(tag, a, b):
        ra, rb = uf.f(a), uf.f(b)
        if ra == rb:
            return False
        if not tag.startswith("user") and refused(ra, rb):
            return False
        merge_log.append((tag, a, b))
        bx = (np.minimum(gbox.get(ra, (nlo[ra], nhi[ra]))[0], gbox.get(rb, (nlo[rb], nhi[rb]))[0]),
              np.maximum(gbox.get(ra, (nlo[ra], nhi[ra]))[1], gbox.get(rb, (nlo[rb], nhi[rb]))[1]))
        fr = ra in free_roots or rb in free_roots
        ok = uf.u(a, b)
        r = uf.f(a)
        gbox[r] = bx
        if fr:
            free_roots.add(r)
        return ok
    for lst_ in same_lists:
        for x_ in lst_[1:]:
            U("user same body", lst_[0], x_)
    # rule 0: the same part placed twice in the same spot (an all-in-one file carrying every variant: three
    # identical lead screws on one axis) is one part, not three that turn against each other
    dup_ = {}
    for x_ in range(N):
        k_ = (names[x_], tuple(np.round(L.lo[x_], 2)), tuple(np.round(L.hi[x_], 2)))
        if k_ in dup_:
            U("R0 duplicate", dup_[k_], x_)
        else:
            dup_[k_] = x_
    # a piece cut off the part a cylinder is mounted on because the rod ends in it (fused.py): it is what the
    # rod drives, screwed onto the rod end
    for rod_, piece_ in getattr(L, "split_attach", ()):
        if rod_ < N and piece_ < N:
            U("rod end in a piece split off its own mount", rod_, piece_)
    if len(free_set) > 1:                      # picked movable parts that touch each other move as one
        for a_, b_ in res:
            if a_ in free_set and b_ in free_set:
                U("user same body", a_, b_)
    # rule 1 (structural): a fastener is a pin with a head, not a lock.  Its raw contacts are replaced by a
    # revolute-with-retention constraint between the parts it joins (see fasteners.py); two screw axes
    # between the same bodies then leave no freedom and the zero-dof rule fuses them, one axis leaves a pivot.
    res_keys0 = list(res.keys())
    ov = overrides or {}
    contacts, syn, pins, fast_nodes, screw_cands = fasteners.apply(
        L, N, node_name, contacts, U, log, accept=ov.get("pivot_on", ()), reject=ov.get("pivot_off", ()))
    for v in syn.values():
        v["designed"] = True
    # nuts drawn loose inside a slot (T-nuts / drop-in nuts / hammer nuts in an aluminium extrusion): in the
    # drawing they float with clearance and touch only their screw, but tightened they clamp the extrusion.
    # Such a nut is fixed to the part around it.
    TNUT = re.compile(r"t[\s_-]?nut|drop[\s_-]?in|hammer[\s_-]?nut|slot[\s_-]?nut|t型螺母|t形螺母|弹簧螺母|彈簧螺母|滑块螺母|滑塊螺母", re.I)
    touch = collections.defaultdict(set)
    for a, b, _, _, _ in contacts:
        touch[a].add(b); touch[b].add(a)
    vol = np.prod(np.maximum(L.hi[:N] - L.lo[:N], 1e-3), axis=1)
    flex_name = lambda i: bool(FLEX.search(names[i]))

    _pt_tri = lambda P, T, cap=np.inf: pt_tri(P, T, cap)
    tn = 0
    for x in range(N):
        if not TNUT.search(names[x]) or any(y < N and y not in fast_nodes for y in touch.get(x, ())):
            continue
        inside = np.nonzero(np.all((L.lo[:N] <= L.lo[x] + 0.5) & (L.hi[:N] >= L.hi[x] - 0.5), axis=1))[0]
        inside = [int(i) for i in inside if i != x and i not in fast_nodes and not FASTENER.search(names[i])]
        # the nut lies wholly inside that part's box and close to its faces (its slot); of several, the closest
        best, bd = None, 4.0
        Vx = np.unique(np.round(L.world_tris(x).reshape(-1, 3), 3), axis=0)
        if len(Vx) > 150:
            Vx = Vx[np.linspace(0, len(Vx) - 1, 150).astype(int)]
        for i in sorted(inside, key=lambda i: vol[i])[:3]:
            Ti, Ti_lo, Ti_hi = L._tris_box(i)
            k_ = np.all((Ti_hi >= L.lo[x] - 2) & (Ti_lo <= L.hi[x] + 2), axis=1)
            if not k_.any():
                continue
            d_ = _pt_tri(Vx, Ti[k_][:1500], bd)
            if d_ < bd:
                best, bd = i, d_
        if best is not None:
            U("R1 T-nut in slot", x, best)
            tn += 1
    if tn:
        log(f"T-nuts clamped in their slots: {tn}")
    # loose parts: a part that touches nothing at all (an LED board clipped into a toolhead, a fan held by
    # its cover) cannot float; it is held by what is right next to it.  Attached to the nearest part
    # within 3 mm, unless that part belongs to the machine's base (then it stays put anyway).
    sizes = collections.Counter(uf.f(x) for x in range(N))
    base_root = max(sizes, key=sizes.get) if sizes else None
    deg = collections.Counter()
    fdeg = collections.Counter()                     # contacts with flexible parts only (a cable-chain end)
    for a, b in res:
        deg[a] += 1
        deg[b] += 1
        if flex_name(b):
            fdeg[a] += 1
        if flex_name(a):
            fdeg[b] += 1
    loose = 0
    for x in range(N):
        if flex_name(x) or WORKPIECE.search(names[x]) or x in rot_side:
            continue
        # a screw that only touches a flexible part (the screws through a cable-chain end into the carriage)
        # is still screwed into the solid part right behind it
        only_flex = deg[x] and fdeg[x] == deg[x]
        if (deg[x] or x in fast_nodes) and not only_flex:
            continue
        near = np.nonzero(np.all((L.lo[:N] <= L.hi[x] + 3) & (L.hi[:N] >= L.lo[x] - 3), axis=1))[0]
        Vx = np.unique(np.round(L.world_tris(x).reshape(-1, 3), 3), axis=0)
        if len(Vx) > 150:
            Vx = Vx[np.linspace(0, len(Vx) - 1, 150).astype(int)]
        best, bd = None, 3.0
        if len(near) > 40:                            # (a crowded toolhead: the nearest ones, not the first ones)
            cx = (L.lo[x] + L.hi[x]) / 2
            near = near[np.argsort(np.linalg.norm(np.clip(cx, L.lo[near], L.hi[near]) - cx, axis=1))]
        for i in near[:40]:
            i = int(i)
            if i == x or flex_name(i) or uf.f(i) == uf.f(x) or WORKPIECE.search(names[i]):   # (not its own duplicate drawing, not the product)
                continue
            Ti, Ti_lo, Ti_hi = L._tris_box(i)
            k_ = np.all((Ti_hi >= L.lo[x] - 3) & (Ti_lo <= L.hi[x] + 3), axis=1)
            if k_.any():
                d_ = _pt_tri(Vx, Ti[k_][:1500], bd)
                if d_ < bd:
                    best, bd = i, d_
        if best is not None and uf.f(best) != base_root:
            U("R1 loose part held by neighbour", x, best)
            loose += 1
    # a small cluster touching only itself (a fan with its two screws, drawn with a little clearance to the
    # toolhead it sits in) is held by whatever it sits against, like a single loose part
    cadj = collections.defaultdict(set)
    for a, b in res:
        # (the product is not part of the cluster: a pusher's pad drawn touching the bottle it holds)
        if not flex_name(a) and not flex_name(b) and not WORKPIECE.search(node_name[a]) and not WORKPIECE.search(node_name[b]):
            cadj[a].add(b)
            cadj[b].add(a)
    seen_c = set()
    for x0 in list(cadj):
        if x0 in seen_c or x0 >= N:
            continue
        comp, st_ = {x0}, [x0]
        while st_:
            for q in cadj[st_.pop()] - comp:
                comp.add(q)
                st_.append(q)
                if len(comp) > 8:
                    break
            if len(comp) > 8:
                break
        seen_c |= comp
        if len(comp) > 8 or any(WORKPIECE.search(names[q]) for q in comp if q < N) or comp & rot_side:
            continue
        if any(fdeg[q] for q in comp):                # a sprocket in its chain: turns, not held
            continue
        comp = [q for q in comp if q < N]
        if not comp or any(uf.f(q) == base_root for q in comp):
            continue
        lo_ = L.lo[comp].min(0)
        hi_ = L.hi[comp].max(0)
        near = [int(i) for i in np.nonzero(np.all((L.lo[:N] <= hi_ + 6) & (L.hi[:N] >= lo_ - 6), axis=1))[0]
                if int(i) not in comp and not flex_name(int(i)) and not WORKPIECE.search(names[int(i)])]
        near = [i for i in near if np.all((L.lo[i] <= hi_ + 6) & (L.hi[i] >= lo_ - 6))]
        # the cluster hangs on through the member nearest its neighbour; inside it the contacts keep their own
        # rules (a stopper cylinder drawn floating with its bracket keeps its stroke).  A rod is not that member:
        # its tip reaches out to the product, the bracket is what is bolted on
        rodlike = lambda q: bool(CYL_ROD.search(names[q]) or re.search(r"\brod\b|活塞杆|活塞桿|piston", names[q], re.I))
        hold = [q for q in comp if not rodlike(q)] or comp
        # a whole cylinder in the cluster (its body and its rod), not a rod nut named after its cylinder
        has_cyl = any(rodlike(q) for q in comp) and any(cylinders.named(names[q]) and not rodlike(q)
                                                         and not FASTENER.search(names[q]) for q in comp)
        Vq = {}
        for q in hold:
            v_ = np.unique(np.round(L.world_tris(q).reshape(-1, 3), 3), axis=0)
            Vq[q] = v_[np.linspace(0, len(v_) - 1, 300).astype(int)] if len(v_) > 300 else v_
        best, bd, bq = None, 6.0, None                # drawn with a little clearance (a fan in its duct)
        for i in near[:60]:
            Ti, Ti_lo, Ti_hi = L._tris_box(i)
            k_ = np.all((Ti_hi >= lo_ - 6) & (Ti_lo <= hi_ + 6), axis=1)
            if k_.any():
                for q in hold:
                    d_ = _pt_tri(Vq[q], Ti[k_][:1500], bd)
                    if d_ < bd:
                        best, bd, bq = i, d_, q
        # a floating bracket with a whole cylinder is bolted on even to the base: left loose, the barrel and
        # its bracket would ride on the rod instead of the rod pushing out of a fixed barrel
        if best is not None and (uf.f(best) != base_root or (len(comp) > 1 and has_cyl)):
            if len(comp) > 1 and has_cyl:
                U("R1 loose part held by neighbour", bq, best)
            else:
                for q in comp:
                    U("R1 loose part held by neighbour", q, best)
            loose += 1
            if __import__("os").environ.get("KS_DBG"):
                print("CLUSTER", [names[q] for q in comp], "->", names[best], round(bd, 2))
    # R1 rod end: parts on a cylinder's rod end that touch nothing but the rod and each other (a lock nut on
    # the thread, a push head, a gripper on its adapter plate drawn 1.4 mm off the rod) ride with the rod.  Without it, it stood in the rod's way as a part of
    # the frame (a lock nut is a fastener without a screw, so nothing else picks it up)
    nbr_ = collections.defaultdict(set)
    for a, b in res:
        if a < N and b < N:
            nbr_[a].add(b)
            nbr_[b].add(a)
    rods_ = [x for x in range(N) if CYL_ROD.search(names[x])]
    for r_ in rods_:
        Tr, Tr_lo, Tr_hi = L._tris_box(r_)
        cand = np.nonzero(np.all((L.lo[:N] <= L.hi[r_] + 2) & (L.hi[:N] >= L.lo[r_] - 2), axis=1))[0]
        done_ = set()
        for x in map(int, cand):
            if x in done_ or x == r_ or uf.f(x) == uf.f(r_) or uf.f(x) == base_root or flex_name(x)                     or WORKPIECE.search(names[x]) or cylinders.named(names[x]):
                continue
            # the parts held together with x by contact (a gripper on its adapter plate), workpieces aside
            comp, st_ = {x}, [x]
            while st_ and len(comp) <= 20:
                for o in nbr_[st_.pop()]:
                    if o not in comp and o != r_ and not WORKPIECE.search(names[o]) and o not in rods_:
                        comp.add(o)
                        st_.append(o)
            if len(comp) <= 20:
                done_ |= comp                         # (a flood cut short is no group: its parts are tried again)
            if len(comp) > 20 or any(uf.f(q) == base_root or uf.f(q) == uf.f(r_) or flex_name(q) for q in comp):
                continue
            if any(cylinders.named(names[q]) for q in comp):
                continue
            touch_ = any(r_ in nbr_[q] for q in comp)
            if not touch_:                            # drawn a little off the rod's end (an adapter plate)
                lo_c, hi_c = L.lo[list(comp)].min(0), L.hi[list(comp)].max(0)
                k_ = np.all((Tr_hi >= lo_c - 2) & (Tr_lo <= hi_c + 2), axis=1)
                if not k_.any():
                    continue
                dmin = 2.0
                vr = np.unique(np.round(Tr[k_].reshape(-1, 3), 3), axis=0)
                vr = vr[np.linspace(0, len(vr) - 1, min(len(vr), 400)).astype(int)]
                for q in comp:
                    if np.all((L.lo[q] <= L.hi[r_] + 2) & (L.hi[q] >= L.lo[r_] - 2)):
                        Tq, Tq_lo, Tq_hi = L._tris_box(q)
                        vq = np.unique(np.round(Tq.reshape(-1, 3), 3), axis=0)
                        vq = vq[np.linspace(0, len(vq) - 1, min(len(vq), 400)).astype(int)]
                        kq = np.all((Tq_hi >= L.lo[r_] - 2) & (Tq_lo <= L.hi[r_] + 2), axis=1)
                        # both ways: a thread end sunk in a solid plug is near the plug's face, not its corners
                        dmin = min(dmin, _pt_tri(vq, Tr[k_][:3000], dmin), _pt_tri(vr, Tq[kq][:3000], dmin))
                if dmin >= 2.0:
                    continue
            for q in comp:
                U("R1 part on a cylinder rod end", q, r_)
            loose += 1
    # a rotary actuator's output is one body: what is mounted on it (a gripper's jaws, their centring sleeves)
    # turns with it
    for a_, b_, _, _ in rot_out:
        comp, st_ = {b_}, [b_]
        while st_ and len(comp) <= 20:
            for o in nbr_[st_.pop()]:
                if o not in comp and o != a_ and not WORKPIECE.search(names[o]) and not flex_name(o):
                    comp.add(o)
                    st_.append(o)
        if len(comp) > 20 or any(uf.f(q) == base_root or uf.f(q) == uf.f(a_) for q in comp):
            continue
        for q in comp:
            U("R1 part on a rotary actuator output", q, b_)
    if loose:
        log(f"loose parts attached to their neighbour: {loose}")
    # R1 soldered: electronic components sit soldered / pressed on their board (a header pin in its plated
    # hole has the clearance of a slide, but it never moves).  Every one of them was a sweep of its own.
    soldered = 0
    for _ in range(3):
        for a, b in res:
            if a >= N or b >= N or uf.f(a) == uf.f(b):
                continue
            ea, eb = bool(ELEC.search(names[a])), bool(ELEC.search(names[b]))
            pa, pb = bool(EPIN.search(names[a])), bool(EPIN.search(names[b]))
            ba, bb = bool(BOARD.search(names[a])), bool(BOARD.search(names[b]))
            # (a tiny part through a board: the terminal pins of a switch soldered on it)
            # (not a motor's shaft or rotor running through a "command board" housing: that turns)
            tiny = lambda i: float(np.max(L.hi[i] - L.lo[i])) <= 12.0 and not _MOTOR_NAME.search(names[i])
            if (ea and not flex_name(b)) or (eb and not flex_name(a)) or ((pa or pb) and (ea or eb or ba or bb)) \
                    or (ba and tiny(b) and not flex_name(b)) or (bb and tiny(a) and not flex_name(a)):
                soldered += U("R1 soldered", a, b)
    if soldered:
        log(f"electronic components fixed on their boards: {soldered}")
    # designed pivots inside multi-body parts (print-in-place hinge, motor rotor, fan impeller): the real
    # contacts of the two halves (which include every clearance face) are replaced by one clean pin
    sibs = collections.defaultdict(list)
    for i in range(N):
        sibs[(L.inst[i][0].split("#")[0], np.round(L.inst[i][3], 5).tobytes())].append(i)
    designed = []                                    # (node a, node b, o, d)
    for lst in sibs.values():
        if len(lst) < 2 or not any("#" in L.inst[i][0] for i in lst):
            continue
        for x in range(len(lst)):
            for y in range(x + 1, len(lst)):
                i, k = lst[x], lst[y]
                if not sibling(i, k):
                    continue
                fx = multibody.fit_axis(L.mesh, L.inst[i][2], L.inst[k][2])
                if fx is None:
                    continue
                M_ = L.inst[i][3]
                o_, d_ = M_[:3, :3] @ fx[0] + M_[:3, 3], M_[:3, :3] @ fx[1]
                P_, N_ = fasteners.pin_points(o_, d_, fx[2], fx[3], max(fx[4], 1.5))
                key = (i, k, "pin", len(syn))
                syn[key] = dict(P=P_, N=N_, Pb=np.zeros((0, 3)), Nb=np.zeros((0, 3)), faces_i=[], faces_j=[],
                                fa=None, fb=None, pin=(o_, d_), designed=True, part=True)
                contacts = [c for c in contacts if {c[0], c[1]} != {i, k}]
                contacts.append((i, k, P_, N_, key))
                designed.append((i, k, o_, d_))
    for pn in pins:
        designed.append((pn["a"], pn["b"], pn["o"], pn["d"]))
    if syn:
        res = dict(res)
        res.update(syn)
    nf = len(fast_nodes)
    mover_nodes = set()
    hinge_movers.bases, hinge_movers.lines = set(), []
    if designed:
        mover_nodes = hinge_movers(L, N, uf, U, contacts, designed, res, log)
    # R2b helper: guided cylinders / slides drawn at a stroke end
    endstop_pairs = set()
    endstop_info = {}

    def endstop_slide(keys):
        Pc, Nc, Pp, Np_ = [], [], [], []
        for key in keys:
            c = res[key]
            for inst, P_, N_, F_, sg in ((key[0], c["P"], c["N"], c.get("fa"), 1.0), (key[1], c["Pb"], c["Nb"], c.get("fb"), -1.0)):
                if F_ is None:
                    return None
                info = L.mesh[L.inst[inst][2]][2]
                kinds = np.array([info[int(f)]["kind"] if 0 <= int(f) < len(info) else "?" for f in F_])
                cyl = kinds == "cylinder"
                Pc.append(P_[cyl]); Nc.append(sg * N_[cyl])
                Pp.append(P_[~cyl]); Np_.append(sg * N_[~cyl])          # end faces, chamfers ...
        Pc, Nc, Pp, Np_ = np.vstack(Pc), np.vstack(Nc), np.vstack(Pp), np.vstack(Np_)
        if DEBUG_ES:
            print("ES keys", [(L.names[k[0]][:14], L.names[k[1]][:14]) for k in keys][:6], "ncyl", len(Pc), "nstop", len(Pp))
        if len(Pc) < 12 or len(Pp) == 0:
            return None
        try:
            jt2, pr2, _ = screw_dof(Pc, Nc)
        except Exception:
            return None
        if len(pr2) != 1 or pr2[0]["type"] != "trans":
            if DEBUG_ES:
                print("   cyl-only:", jt2, [p["type"] for p in pr2])
            return None
        a = pr2[0]["dir"] / np.linalg.norm(pr2[0]["dir"])
        # surfaces that resist the axial slide must all face the same way (a one-sided stop), never both ways
        ax = Np_ @ a
        stop = np.abs(ax) > 0.25
        if DEBUG_ES:
            print("   dir ok; stops +", int((ax[stop] > 0).sum()), " -", int((ax[stop] < 0).sum()))
        if stop.any() and min((ax[stop] > 0).mean(), (ax[stop] < 0).mean()) > 0.05:
            return None
        # which stroke end is drawn?  A stop on the housing's outer end face = rod plate resting on the body
        # (retracted: it can only go out).  A stop inside the housing = piston against the front cover
        # (extended: it can only come back in).
        k0, k1 = int(keys[0][0]), int(keys[0][1])
        span = {}
        for k in (k0, k1):
            V = L.mesh[L.inst[k][2]][0] @ L.inst[k][3][:3, :3].T + L.inst[k][3][:3, 3]
            pr = V @ a
            span[k] = (pr.min(), pr.max())
        sp = float(np.median(Np_[stop] @ a * 0 + (Pp[stop] @ a))) if stop.any() else None
        inside = [k for k in (k0, k1) if sp is not None and span[k][0] + 2.0 < sp < span[k][1] - 2.0]
        vol = lambda k: np.prod(L.hi[k] - L.lo[k])
        if inside:
            house = inside[0] if len(inside) == 1 else max(inside, key=vol)
            mover = k1 if house == k0 else k0
            ch, cm = (L.lo[house] + L.hi[house]) / 2, (L.lo[mover] + L.hi[mover]) / 2
            free = (1.0 if (ch - cm) @ a >= 0 else -1.0) * a          # extended: back toward the housing
        else:
            house = max((k0, k1), key=vol)
            mover = k1 if house == k0 else k0
            ch, cm = (L.lo[house] + L.hi[house]) / 2, (L.lo[mover] + L.hi[mover]) / 2
            free = (1.0 if (cm - ch) @ a >= 0 else -1.0) * a          # retracted: out, away from the housing
        return jt2, pr2, free, mover
    def round_fits(keys):
        """contact points on cylindrical faces only (shaft in hole, pin in slot): what defines how a part
        moves once its flat resting / bolted faces are ignored"""
        Pc, Nc = [np.zeros((0, 3))], [np.zeros((0, 3))]
        for key in keys:
            c = res.get(key)
            if c is None or len(key) >= 3:
                continue
            for inst, P_, N_, F_, sg in ((key[0], c["P"], c["N"], c.get("fa"), 1.0), (key[1], c["Pb"], c["Nb"], c.get("fb"), -1.0)):
                if F_ is None or not len(P_) or len(F_) != len(P_):
                    continue
                info = L.mesh[L.inst[inst][2]][2]
                kinds = np.array([info[int(f)]["kind"] if 0 <= int(f) < len(info) else "?" for f in F_])
                sel = kinds == "cylinder"
                Pc.append(P_[sel])
                Nc.append(sg * N_[sel])
        P_, N_ = np.vstack(Pc), np.vstack(Nc)
        return (P_, N_) if len(P_) >= 6 else (np.zeros((0, 3)), np.zeros((0, 3)))
    key_dof = {}

    def guide_slide(real):
        """a carriage on its rail(s) that also brushes something else at the side (a block grazing the frame,
        a fillet that just touches): the rail contacts alone allow sliding, the extra contact's faces are
        parallel to the sliding direction, but its slightly tilted mesh normals lock everything when all are
        taken together.  Keep the rail contacts, and of the others only what faces the sliding direction (end
        stops).  Returns (type, prims) of a slide, or None."""
        best, d = 0, None
        for P_, N_, key in real:
            if key not in key_dof:
                try:
                    _, pr_, _ = screw_dof(P_, N_)
                    key_dof[key] = pr_[0]["dir"] if len(pr_) == 1 and pr_[0]["type"] == "trans" else None
                except Exception:
                    key_dof[key] = None
            if key_dof[key] is not None and len(P_) > best:
                best, d = len(P_), np.asarray(key_dof[key], float)
        if d is None:
            return None
        d = d / np.linalg.norm(d)
        Ps, Ns, guide_pts = [], [], 0
        for P_, N_, key in real:
            if key_dof[key] is not None and abs(np.asarray(key_dof[key]) @ d) > np.cos(np.radians(3)):
                Ps.append(P_); Ns.append(N_); guide_pts += len(P_)
            else:
                k_ = np.abs(N_ @ d) > 0.5
                Ps.append(P_[k_]); Ns.append(N_[k_])
        P_, N_ = np.vstack(Ps), np.vstack(Ns)
        if guide_pts < 0.5 * sum(len(x[0]) for x in real):
            return None                        # the rail is not what carries this pair
        if len(P_) > MAXPTS:
            sel = np.random.default_rng(0).choice(len(P_), MAXPTS, replace=False)
            P_, N_ = P_[sel], N_[sel]
        try:
            jt_, pr_, _ = screw_dof(P_, N_)
        except Exception:
            return None
        if len(pr_) == 1 and pr_[0]["type"] == "trans" and abs(np.asarray(pr_[0]["dir"]) @ d) > np.cos(np.radians(3)):
            return jt_ + "（導軌）", pr_
        return None
    # a cylinder's rod-end fitting (clevis, knuckle, rod eye) against the part it drives: the side face of the
    # eye between the clevis plates.  Sampled thinly, the pin itself may be missed and the pair reads as two flat
    # faces (rotation about their normal + sliding); that is not a bolted joint but the pin: a revolute about the
    # eye's own bore axis (which lies along that normal)
    def clevis_pin(prims, keys):
        rots = [p_ for p_ in prims if p_["type"] == "rot"]
        if len(rots) != 1:
            return None
        n_ = np.asarray(rots[0]["axis"], float)
        n_ = n_ / max(np.linalg.norm(n_), 1e-12)
        for key in keys:
            if len(key) >= 3:
                continue
            for x in key[:2]:
                if x >= N or not CLEVIS.search(names[x]) or CYL_BARREL.search(names[x]):
                    continue
                _, _, r_, M_ = L.inst[x]
                R_, t_ = M_[:3, :3], M_[:3, 3]
                c_ = (L.lo[x] + L.hi[x]) / 2
                # the eye's bore: along the face normal (side face of the eye between clevis plates), or across
                # it (the fitting's end face against the part, the pin crosswise through the eye; the threaded
                # bore for the rod runs along the normal and is passed over then)
                best = None
                for fi in L.mesh[r_][2]:
                    if fi.get("kind") != "cylinder" or float(fi.get("r", 0)) < 2.0:
                        continue
                    d_ = R_ @ np.asarray(fi["ez"], float)
                    cs = abs(d_ @ n_)
                    rank = 0 if cs > np.cos(np.radians(5)) else 1 if cs < np.sin(np.radians(5)) else None
                    if rank is None:
                        continue
                    o_ = R_ @ np.asarray(fi["o"], float) + t_
                    dist = np.linalg.norm(np.cross(c_ - o_, d_))
                    if best is None or (rank, dist) < best[:2]:
                        best = (rank, dist, o_, d_)
                if best is not None and best[0] == 1:
                    # crosswise pin: only if the fitting also has a bore square to it (the rod's thread)
                    if not any(fi.get("kind") == "cylinder" and float(fi.get("r", 0)) >= 3.0 and
                               abs((R_ @ np.asarray(fi["ez"], float)) @ best[3]) < np.sin(np.radians(5)) for fi in L.mesh[r_][2]):
                        best = None
                if best is not None:
                    d_ = best[3] if best[0] == 1 else best[3] * np.sign(best[3] @ n_)
                    return {"type": "rot", "axis": d_, "point": best[2], "pitch": 0.0}
        return None

    # rule 2: zero-DOF contacts are rigid; iterate at group level
    for it in range(14):
        agg = collections.defaultdict(list)
        for a, b, P, Nn, key in contacts:
            ga, gb = uf.f(a), uf.f(b)
            if ga != gb:
                agg[(min(ga, gb), max(ga, gb))].append((P, Nn, key))
        merged = 0
        gdof = {}
        link = {}

        def lf(x):
            link.setdefault(x, x)
            while link[x] != x:
                link[x] = link[link[x]]
                x = link[x]
            return x
        for a, b, _, _, key in contacts:                # bodies already held together by a designed pivot
            if len(key) >= 3:
                link[lf(uf.f(a))] = lf(uf.f(b))
        movers = {uf.f(x) for x in mover_nodes}
        deferred = []
        for (ga, gb), lst in agg.items():
            pinned = any(len(x[2]) >= 3 for x in lst)
            if pinned:
                lst = [x for x in lst if len(x[2]) >= 3]   # other contacts of a pivoted pair are stops
            elif link and (ga in movers or gb in movers) and lf(ga) == lf(gb):
                continue                                   # e.g. the closed door against the frame: a stop
            real = [x for x in lst if len(x[2]) < 3]
            P = np.vstack([x[0] for x in real]) if real else np.zeros((0, 3))
            Nn = np.vstack([x[1] for x in real]) if real else np.zeros((0, 3))
            alt = refused(ga, gb)                      # a part the user called movable (see round_fits)
            if len(P) > MAXPTS:
                sel = np.random.default_rng(0).choice(len(P), MAXPTS, replace=False)
                P, Nn = P[sel], Nn[sel]
            for x in lst:                              # pin constraints of fasteners are never thinned out
                if len(x[2]) >= 3:
                    P, Nn = np.vstack([P, x[0]]), np.vstack([Nn, x[1]])
            try:
                jt, prims, _ = screw_dof(P, Nn)
            except Exception:
                continue
            if alt and len(prims) not in (1, 2):
                # locked (or only resting) as drawn: take the motion its round fits allow, ignoring flat
                # resting / bolted faces
                P2, N2 = round_fits([x[2] for x in real])
                try:
                    jt2, pr2, _ = screw_dof(P2, N2) if len(P2) else (None, [], None)
                except Exception:
                    jt2, pr2 = None, []
                if len(pr2) in (1, 2):
                    jt, prims = jt2 + "（使用者指定可動）", pr2
            if not alt and not (len(prims) == 1 and prims[0]["type"] == "trans") and len(real) >= 2:
                g3 = guide_slide(real)
                if g3 is not None:
                    jt, prims = g3
            if len(prims) >= 3 and not alt:
                pin = clevis_pin(prims, [x[2] for x in real])
                if pin is not None:
                    jt, prims = "樞轉（缸桿接頭銷）", [pin]
            gdof[(ga, gb)] = (jt, prims, [x[2] for x in lst])
            if not prims:
                es = endstop_slide([x[2] for x in lst]) if any(GUIDED_CYL.search(node_name[x]) or SLIDE_HINT.search(node_name[x])
                                                               for x in range(NN) if uf.f(x) in (ga, gb)) else None
                if es is not None:
                    # R2b: rods sliding in bores, blocked only by touching end faces = a stroke end, not a lock
                    gdof[(ga, gb)] = (es[0], es[1], [x[2] for x in lst])
                    endstop_pairs.add((ga, gb))
                    endstop_info[(ga, gb)] = (es[2], es[3])
                    continue
                if ga in movers or gb in movers:
                    deferred.append((ga, gb, "R2 zero-dof"))    # decided after the fixed structure has settled
                    continue
                merged += U("R2 zero-dof", ga, gb)
                merge_why.append(("R2", ga, gb, [k_ for k_ in gdof[(ga, gb)][2] if len(k_) == 2][:4]))
            elif len(prims) >= 3 and not thrust(P, Nn):
                if ga in movers or gb in movers:
                    deferred.append((ga, gb, "R8 bolted"))
                    continue
                merged += U("R8 bolted", ga, gb)          # R8: resting machine parts are bolted (bolts omitted in CAD)
                merge_why.append(("R8", ga, gb, [k_ for k_ in gdof[(ga, gb)][2] if len(k_) == 2][:4]))
                bolted[0] += 1
        if merged == 0 and deferred:
            # things that touch a swinging body: bonded to it (handle, tape, magnets) unless they belong to
            # the structure the pivot hangs on, in which case the contact is just where it comes to rest.
            # That structure: what the pivot's fixed half reaches through touching parts without passing
            # through a swinging body (a door's flanged bearing sits in the hinge base, on the side panel
            # the closed door rests against; the bearing is not fused to its base yet at this point)
            gadj = collections.defaultdict(set)
            for a_, b_, _, _, k_ in contacts:
                if len(k_) < 3:
                    ga_, gb_ = uf.f(a_), uf.f(b_)
                    if ga_ != gb_:
                        gadj[ga_].add(gb_)
                        gadj[gb_].add(ga_)
            mv_g = {uf.f(x) for x in mover_nodes}
            hang = {uf.f(x) for x in hinge_movers.bases} - mv_g
            fr_ = list(hang)
            for _h in range(6):
                fr_ = [y for x in fr_ for y in gadj[x] if y not in hang and y not in mv_g and not hang.add(y)]
            for ga, gb, tag in deferred:
                la, lb = lf(uf.f(ga)), lf(uf.f(gb))
                if la == lb and uf.f(ga) != uf.f(gb):
                    continue
                if (uf.f(ga) in mv_g and uf.f(gb) in hang) or (uf.f(gb) in mv_g and uf.f(ga) in hang):
                    continue
                # a door closed against the lid: two bodies on hinges of their own, each swings by itself
                ln_a = {k_ for k_, ln_ in enumerate(hinge_movers.lines) if any(uf.f(x) == uf.f(ga) for x in ln_)}
                ln_b = {k_ for k_, ln_ in enumerate(hinge_movers.lines) if any(uf.f(x) == uf.f(gb) for x in ln_)}
                if ln_a and ln_b and not (ln_a & ln_b):
                    continue
                if U(tag, ga, gb):
                    merged += 1
                    link[lf(la)] = lf(lb)
        log(f"iteration {it}: merged {merged}")
        if merged == 0:
            break

    # ---------------- joints between groups
    joints, resting, other = [], [], []
    for (ga, gb), (jt, prims, keys) in gdof.items():
        ga, gb = uf.f(ga), uf.f(gb)
        if ga == gb:
            continue
        nr = sum(p["type"] == "rot" for p in prims)
        nt = len(prims) - nr
        if (nr, nt) in ((1, 0), (0, 1), (1, 1)):
            kind = {(1, 0): "R", (0, 1): "P", (1, 1): "C"}[(nr, nt)]
            if kind in ("R", "C"):
                pr = [p for p in prims if p["type"] == "rot"][0]
                d, p = pr["axis"], pr["point"]
                # snap to the nearest exact CAD cylinder axis of the contacting faces
                best, bdist = None, 1e9
                for key in keys:
                    if len(key) >= 3:
                        continue
                    c = res[key]
                    for inst, faces in ((key[0], c["faces_i"]), (key[1], c["faces_j"])):
                        ax = L.exact_axis(inst, faces)
                        if ax is None:
                            continue
                        o, dd, radii = ax
                        dist = np.linalg.norm(np.cross(o - p, d))
                        tol = max(1.0, max(radii) if radii else 1.0)
                        if abs(dd @ d) > np.cos(np.radians(2)) and dist < tol and dist < bdist:
                            best, bdist = (o, dd * np.sign(dd @ d)), dist
                exact = best is not None
                if best:
                    p, d = best
                for key in keys:                       # pivot about a screw: use the screw axis itself
                    if len(key) >= 3:
                        po, pd = res[key]["pin"]
                        if abs(pd @ d) > np.cos(np.radians(3)) and np.linalg.norm(np.cross(po - p, pd)) < 1.5:
                            p, d, exact = po, pd * np.sign(pd @ d), True
                            jt = "內建樞軸 built-in pivot" if res[key].get("part") else "螺絲樞轉 screw pivot"
                            break
            else:
                d = [p for p in prims if p["type"] == "trans"][0]["dir"]
                p = np.mean(np.vstack([res[k]["P"] for k in keys]), 0)
            jd = dict(g1=ga, g2=gb, kind=kind, p=p, d=d, p2=p.copy(), d2=d.copy(),
                      R1_0=np.eye(3), R2_0=np.eye(3), label=jt, keys=keys,
                      exact=(kind in ("R", "C") and exact))
            if any(len(k_) >= 3 for k_ in keys):
                jd["designed"] = True
            for (a_, b_), (fd_, fi_) in endstop_info.items():
                if kind == "P" and (uf.f(a_), uf.f(b_)) in ((ga, gb), (gb, ga)):
                    jd["endstop"] = True
                    jd["free_dir"], jd["free_inst"] = np.asarray(fd_, float), fi_
            joints.append(jd)
        elif nr + nt >= 3:
            resting.append((ga, gb, jt))
        else:
            other.append((ga, gb, jt))
    # ---------------- design-intent rules on candidate joints
    def names_of(g):
        return [node_name[x] for x in range(NN) if uf.f(x) == g]
    gnames = collections.defaultdict(list)
    for x in range(NN):
        gnames[uf.f(x)].append(node_name[x])
    baxes = [(b["o"], b["d"]) for b in bear.values()]
    kept, suspect, pressfit = [], [], 0
    c_pending = []
    bear_nodes = set(bear) | {b["outer"] for b in bear.values()}
    bnode_group = lambda g: any(x in bear_nodes for x in range(NN) if uf.f(x) == g)
    coax = []
    rest = []
    for j in joints:
        hit = None
        if j["kind"] in ("R", "C"):
            for o, d in baxes:
                if abs(d @ j["d"]) > np.cos(np.radians(1)) and np.linalg.norm(np.cross(j["p"] - o, d)) < 0.5:
                    hit = (o, d)
                    break
        if hit is None:
            rest.append(j)
            continue
        o, d = hit
        P = np.vstack([res[k]["P"] for k in j["keys"]])
        q = P - o
        j["crad"] = float(np.median(np.linalg.norm(q - np.outer(q @ d, d), axis=1)))
        coax.append(j)
    # R3a: fits on a bearing ring itself are press fits
    for j in coax:
        if any(k[0] in bear or k[1] in bear for k in j["keys"]):
            pressfit += U("R3a bearing fit", j["g1"], j["g2"])
            j["done"] = True
    # bearing-separated group pairs: slip joints between them are redundant, not press fits
    bpairs = set()
    for i_, b in bear.items():
        a_, c_ = uf.f(i_), uf.f(b["outer"])
        bpairs.add((min(a_, c_), max(a_, c_)))
    def bsep(j):
        a_, c_ = uf.f(j["g1"]), uf.f(j["g2"])
        return (min(a_, c_), max(a_, c_)) in bpairs
    # R3b: other coaxial parts (seals, spacers, housings) stick to their largest-radius partner
    by_group = collections.defaultdict(list)
    for j in coax:
        if not j.get("done") and not bsep(j):
            by_group[j["g1"]].append(j)
            by_group[j["g2"]].append(j)
    for g, lst in by_group.items():
        live = [j for j in lst if uf.f(j["g1"]) != uf.f(j["g2"]) and not bsep(j)]
        if not live:
            continue
        top = max(live, key=lambda j: j["crad"])
        pressfit += U("R3b coaxial part", top["g1"], top["g2"])
    for j in coax:
        if uf.f(j["g1"]) != uf.f(j["g2"]):
            rest.append(j)                                   # remaining coaxial slip joints (redundant R)
    # R3c: a linear bearing slides on its rod only; its outer cylinder sits in a clamp / saddle.
    # Of the coaxial fits a linear-bearing group has, all but the smallest radius are seats -> fixed.
    def fit_rad(j):
        d_ = np.asarray(j["d"], float); d_ = d_ / (np.linalg.norm(d_) + 1e-12)
        q_ = np.vstack([res[k]["P"] for k in j["keys"]]) - np.asarray(j["p"], float)
        return float(np.median(np.linalg.norm(q_ - np.outer(q_ @ d_, d_), axis=1)))
    for _ in range(4):
        lin = collections.defaultdict(list)
        gn = collections.defaultdict(list)
        for x in range(NN):
            gn[uf.f(x)].append(node_name[x])
        for j in rest:
            a_, b_ = uf.f(j["g1"]), uf.f(j["g2"])
            if j["kind"] == "C" and a_ != b_:
                for g_, o_ in ((a_, b_), (b_, a_)):
                    if any(LIN_BEARING.search(n) for n in gn[g_]):
                        lin[g_].append((j, o_))
        merged = False
        for g_, lst in lin.items():
            for j, o_ in lst:
                if uf.f(j["g1"]) == uf.f(j["g2"]):
                    continue
                d_ = np.asarray(j["d"], float); d_ = d_ / (np.linalg.norm(d_) + 1e-12)
                co = [(k, ok) for k, ok in lst if ok != o_ and uf.f(k["g1"]) != uf.f(k["g2"])
                      and abs(np.asarray(k["d"], float) @ d_) / (np.linalg.norm(k["d"]) + 1e-12) > np.cos(np.radians(3))
                      and np.linalg.norm(np.cross(np.asarray(k["p"], float) - np.asarray(j["p"], float), d_)) < 1.0]
                if co and fit_rad(j) > min(fit_rad(k) for k, _ in co) + 0.3:
                    U("R3c linear bearing seat", j["g1"], j["g2"])
                    suspect.append(("C→固定(直線軸承座)", [], []))
                    merged = True
        if not merged:
            break
    # R3d: a guide rod is clamped where its ends sit (the frame, the gantry's end blocks); only what rides
    # in between slides on it.  Left as a fit at both ends, the rod floats along and turns about its axis,
    # and a slider on two such rods (a CoreXY toolhead) rocks about one of them.
    for x in range(N):
        if not GUIDE_ROD.search(names[x]) or LEAD_RE.search(names[x]) or CYL_ROD.search(names[x]) or \
                ROD_NOT_GUIDE.search(names[x]) or sum(1 for y in range(NN) if uf.f(y) == uf.f(x)) > 1:
            continue
        gx = uf.f(x)
        mine = [j for j in rest if gx in (uf.f(j["g1"]), uf.f(j["g2"])) and uf.f(j["g1"]) != uf.f(j["g2"])
                and j["kind"] in ("C", "R")]
        if len(mine) < 2:
            continue
        T_ = L.world_tris(x).reshape(-1, 3)
        ends, mid = [], []
        for j in mine:
            d_ = np.asarray(j["d"], float); d_ = d_ / (np.linalg.norm(d_) + 1e-12)
            ax = T_ @ d_
            lo_, hi_ = float(ax.min()), float(ax.max())
            if hi_ - lo_ < 3 * float(np.ptp(T_ - np.outer(ax, d_), axis=0).max()):
                continue                                    # not long and thin along this joint's axis
            Pj = np.vstack([res[k]["P"] for k in j.get("keys", []) if k in res and len(res[k]["P"])] or [np.zeros((0, 3))])
            if not len(Pj):
                continue
            a_ = Pj @ d_
            # a linear bearing touching the rod rides on it, even drawn at the end of its stroke
            rides = any(LIN_BEARING.search(node_name[n_]) for k in j.get("keys", []) for n_ in k[:2] if n_ != x)
            (ends if (a_.min() < lo_ + 2.0 or a_.max() > hi_ - 2.0) and not rides else mid).append(j)
        cylg = lambda g_: any(GUIDED_CYL.search(node_name[y]) or CYL_BARREL.search(node_name[y]) or cylinders.named(node_name[y])
                              for y in range(NN) if uf.f(y) == g_)
        if any(cylg(uf.f(j["g1"])) or cylg(uf.f(j["g2"])) for j in mine):
            continue                                        # a cylinder's piston rod: that slide is the stroke
        if ends and mid:
            for j in ends:
                U("R3d guide rod end held", j["g1"], j["g2"])
                suspect.append(("C/R→固定(導桿端部夾持)", [], []))
    rest = [j for j in rest if uf.f(j["g1"]) != uf.f(j["g2"])]
    gnames = collections.defaultdict(list)
    gmem = collections.defaultdict(list)
    for x in range(NN):
        gnames[uf.f(x)].append(node_name[x])
        gmem[uf.f(x)].append(x)

    def cyl_axis(j, n1, n2):
        """a part with a cylinder model number on either side and the joint running along that part"""
        d_ = np.asarray(j["d"], float)
        d_ = d_ / (np.linalg.norm(d_) + 1e-12)
        p_ = np.asarray(j.get("p", np.zeros(3)), float)
        # the cylinder must be at this contact: one of its parts, or lying along the slide right next to it.
        # Elsewhere in the group it is not (the legs of a filling head, whose dosing cylinders ride on it,
        # standing in holes of the table)
        keyp = {int(x) for k in j.get("keys", ()) for x in k}
        for g_ in (uf.f(j["g1"]), uf.f(j["g2"])):
            for x_ in gmem[g_]:
                # the body's name, not the rod's: a rod (SC-80x60-CB_r) threaded into a block of the frame is
                # no stroke of its own
                if x_ >= N or not cylinders.named(node_name[x_]) or CYL_ROD.search(node_name[x_])                         or re.search(r"(?<![a-z])rod(?![a-z])|活塞杆|活塞桿|piston", node_name[x_], re.I):
                    continue
                at_ = x_ in keyp
                if j["kind"] == "P" and at_:
                    return True
                if not at_ and not np.all((L.lo[x_] - 5 <= p_) & (p_ <= L.hi[x_] + 5)):
                    continue
                V_ = L.world_tris(x_).reshape(-1, 3)
                ax_, el_ = cylinders.long_axis(V_)
                if el_ > 1.15 and abs(ax_ @ d_) > 0.9:
                    return True
        return False

    def cyl_geo(j):
        try:
            g_ = cylinders.geometry(L, dict(N=N, uf=uf, groups=gmem), j, res)
        except Exception:
            return None
        if g_ is None:
            return None
        g_["barrel"], g_["rod"] = uf.f(g_["barrel"]), uf.f(g_["rod"])
        g_["d"] = g_["d"].tolist()
        return g_
    for j in rest:
        n1, n2 = gnames[uf.f(j["g1"])], gnames[uf.f(j["g2"])]
        if j.get("endstop"):
            cyl = any(GUIDED_CYL.search(n) or cylinders.named(n) for n in n1 + n2)
            j["label"] = "氣壓缸 cylinder stroke（導桿型，CAD 畫在行程端點）" if cyl else "滑動副 prismatic（端面為行程端點）"
            kept.append(j)
            continue
        if "crad" in j:
            j["kind"] = "R"
            kept.append(j)
            continue
        bar = any(CYL_BARREL.search(n) and not CYL_ROD.search(n) for n in n1 + n2)
        rod = any(CYL_ROD.search(n) for n in n1 + n2)
        if bar and rod and j["kind"] in ("C", "P", "R"):
            j["kind"], j["label"] = "P", "氣壓缸 cylinder stroke"   # R4: cylinder rod = stroke
            cg = cyl_geo(j)
            if cg is not None:
                j["cyl_geo"] = cg                                  # where the piston is: anchors the stroke
            kept.append(j)
            continue
        if j["kind"] == "C" and any(CLEVIS.search(n) for n in n1 + n2) and not cyl_axis(j, n1, n2):
            j["kind"], j["label"] = "R", "樞轉銷 pivot"         # R6 exception: cylinder mounting pivots
            kept.append(j)
            continue
        # R4b: a cylinder by its model number (AirTAC, CKD, SMC ...) on either side, the slide along its body
        if j["kind"] in ("C", "P") and cyl_axis(j, n1, n2):
            j["kind"], j["label"] = "P", "氣壓缸 cylinder stroke"
            cg = cyl_geo(j)
            if cg is not None:
                j["cyl_geo"] = cg
            kept.append(j)
            continue
        # R4c: no name: a rod in a blind bore, out at one end only (cylinders.geometry)
        if j["kind"] in ("C", "P") and not any(GUIDE.search(n) or LEAD_RE.search(n) for n in n1 + n2):
            cg = cyl_geo(j)
            if cg is not None:
                j["kind"], j["label"] = "P", "氣壓缸 cylinder stroke（依形狀推定）"
                j["cyl_geo"] = cg
                kept.append(j)
                continue
        if j["kind"] == "C" and not any(GUIDE.search(n) for n in n1 + n2):
            c_pending.append(j)                              # R6 (generic): decided later by loop membership
            continue
        if not any(MOTION_HINT.search(n) for n in n1 + n2):
            j["label"] = j["label"] + "（無名稱線索，待確認）"     # R5 (generic): keep, but flag for review
            j["unconfirmed"] = True
        kept.append(j)
    # R7: a revolute coaxial with a cylinder stroke axis is the threaded rod end -> fixed
    strokes = [j for j in kept if j["kind"] == "P" and "cylinder" in j.get("label", "")]
    k2 = []
    for j in kept:
        if j["kind"] == "R" and any(abs(s_["d"] @ j["d"]) > np.cos(np.radians(2)) and
                                     np.linalg.norm(np.cross(j["p"] - s_["p"], s_["d"])) < 2.0 for s_ in strokes):
            U("R7 rod end thread", j["g1"], j["g2"])            # coaxial with the stroke: threaded rod end
            suspect.append(("R→固定(活塞桿端螺紋)", [], []))
        elif j["kind"] == "R" and j["label"].startswith("樞轉") and \
                any(abs(s_["d"] @ j["d"]) > np.cos(np.radians(20)) for s_ in strokes):
            suspect.append(("R→忽略(與行程近平行的偶然接觸)", [], []))   # incidental, not a constraint
        else:
            k2.append(j)
    kept = k2
    # re-map surviving joints to (possibly merged) groups
    joints = []
    for j in kept:
        j["g1"], j["g2"] = uf.f(j["g1"]), uf.f(j["g2"])
        if j["g1"] != j["g2"]:
            joints.append(j)
    log(f"R8 bolted resting contacts: {bolted[0]}")
    log(f"rules: press-fit merged {pressfit}, suspect->fixed {len(suspect)}, kept {len(joints)}")
    for a_, b_, o_, d_ in rot_out:                             # rotary actuator -> its output, driven
        ga_, gb_ = uf.f(a_), uf.f(b_)
        if ga_ != gb_:
            joints.append(dict(g1=ga_, g2=gb_, kind="R", p=o_, d=d_, p2=o_.copy(), d2=d_.copy(), R1_0=np.eye(3),
                               R2_0=np.eye(3), label=f"旋轉缸 rotary actuator（{names[a_][:24]}）", keys=[], exact=True))
    for i, b in bear.items():                                  # bearing: inner <-> outer revolute
        gi, go = uf.f(i), uf.f(b["outer"])
        if gi != go:
            joints.append(dict(g1=go, g2=gi, kind="R", p=b["o"], d=b["d"], p2=b["o"].copy(), d2=b["d"].copy(),
                               R1_0=np.eye(3), R2_0=np.eye(3), label="軸承 bearing", keys=[]))
    def A_groups(g):
        return [x for x in range(NN) if uf.f(x) == g]

    def axisym(g, p, d):
        """every face of the group is a surface of revolution about (p, d) or a plane normal to d"""
        for x in A_groups(g):
            if x >= N or x in fast_nodes:
                continue
            _, _, r_, M_ = L.inst[x]
            R_, t_ = M_[:3, :3], M_[:3, 3]
            for f in L.mesh[r_][2]:
                if f["kind"] == "plane":
                    if abs(abs((R_ @ f["ez"]) @ d) - 1) > 1e-3:
                        return False
                elif f["kind"] in ("cylinder", "cone", "torus", "sphere"):
                    o = R_ @ f["o"] + t_
                    if f["kind"] != "sphere" and abs(abs((R_ @ f["ez"]) @ d) - 1) > 1e-3:
                        return False
                    if np.linalg.norm(np.cross(o - p, d)) > 0.5:
                        return False
                else:
                    return False
        return True

    def size(g):
        xs = [x for x in A_groups(g) if x < N]
        return np.linalg.norm(L.hi[xs].max(0) - L.lo[xs].min(0)) if xs else 0.0

    def small_vs(g, h):
        return size(g) < 0.5 * size(h)
    # R11 (generic): missing pins between touching parts with coaxial equal holes
    pins = 0
    by_pair = collections.defaultdict(list)
    for o, d, r, i, k in pin_cands:
        if i in flex or k in flex:
            continue                           # links of a drag chain, belts: not rigid joints
        gi_, gk_ = uf.f(i), uf.f(k)
        if gi_ != gk_:
            by_pair[(min(gi_, gk_), max(gi_, gk_))].append((o, d, r, i, k))
    slides = collections.defaultdict(list)        # holes along a slide axis are rod passages, not bolt holes
    for j in joints:
        if j["kind"] == "P" and j.get("endstop"):
            g1_, g2_ = uf.f(j["g1"]), uf.f(j["g2"])
            slides[(min(g1_, g2_), max(g1_, g2_))].append(np.asarray(j["d"], float) / np.linalg.norm(j["d"]))
    piv_pairs = {frozenset((uf.f(j["g1"]), uf.f(j["g2"]))) for j in joints if j.get("designed")}
    # holes that already hold a drawn screw say nothing about missing bolts: that screw's own rule decides
    fax = [a_ for a_ in (fasteners.part_axis(L, x) for x in fast_nodes if x < N) if a_ is not None]
    FO = np.array([a_["o"] for a_ in fax]) if fax else np.zeros((0, 3))
    FD = np.array([a_["d"] for a_ in fax]) if fax else np.zeros((0, 3))
    FA = np.array([[a_["a0"], a_["a1"]] for a_ in fax]) if fax else np.zeros((0, 2))

    def occupied(o, d):
        if not len(FO):
            return False
        par = np.abs(FD @ d) > np.cos(np.radians(2))
        if not par.any():
            return False
        q = o - FO[par]
        ax_ = np.einsum("ij,ij->i", q, FD[par])
        off = np.linalg.norm(q - ax_[:, None] * FD[par], axis=1)
        return bool(((off < 0.8) & (ax_ > FA[par, 0] - 5) & (ax_ < FA[par, 1] + 5)).any())
    # a lead / ball screw through those holes (the frame's bosses and the carriage's nut): the holes are its
    # passage, and the screw moves the carriage along that axis -- a pin there would lock the table.
    # (A plain pin or axle drawn through both parts is no reason to skip: the two turn about it and do not
    #  slide along it, which is just what the inferred pin says, and it supplies that axial hold.)
    screw_g = {uf.f(x) for x in range(N) if LEAD_RE.search(names[x]) and not re.search(r"nut|螺母|螺帽|block|座", names[x], re.I)}
    shaft_ax = [(uf.f(j["g1"]), uf.f(j["g2"]), np.asarray(j["p"], float),
                 np.asarray(j["d"], float) / np.linalg.norm(j["d"])) for j in joints + c_pending
                if j["kind"] in ("R", "C") and (uf.f(j["g1"]) in screw_g or uf.f(j["g2"]) in screw_g)]

    def shaft_through(o, d, ga_, gb_):
        for g1_, g2_, p_, d_ in shaft_ax:
            pair = {g1_, g2_}
            if len(pair & {ga_, gb_}) != 1 or abs(d_ @ d) < np.cos(np.radians(2)):
                continue
            if np.linalg.norm(np.cross(o - p_, d_)) < 0.8:
                return True
        return False
    # a carriage on its rail (linear guide): the ball grooves of carriage and rail are small round surfaces
    # running along the slide, several of them side by side -- they look like a pattern of coaxial holes
    # but are raceways
    grooves = collections.defaultdict(list)
    for j in joints:
        if j["kind"] == "P" and not j.get("endstop"):
            g1_, g2_ = uf.f(j["g1"]), uf.f(j["g2"])
            grooves[(min(g1_, g2_), max(g1_, g2_))].append(np.asarray(j["d"], float) / np.linalg.norm(j["d"]))
    for (ga_, gb_), lst in by_pair.items():
        if frozenset((ga_, gb_)) in piv_pairs:
            continue                           # the pivot between these two is already known
        gr = grooves.get((ga_, gb_), [])
        lst = [c for c in lst if not (c[2] < 4.0 and any(abs(c[1] @ a_) > np.cos(np.radians(3)) for a_ in gr))]
        sl = slides.get((ga_, gb_), [])
        lst = [c for c in lst if not any(abs(c[1] @ a_) > np.cos(np.radians(3)) for a_ in sl)]
        lst = [c for c in lst if not occupied(c[0], c[1]) and not shaft_through(c[0], c[1], ga_, gb_)]
        if not lst:
            continue
        axes = []
        for o, d, r, i, k in lst:
            if not any(abs(d @ d2) > np.cos(np.radians(1)) and np.linalg.norm(np.cross(o - o2, d)) < 0.5 for o2, d2 in axes):
                axes.append((o, d))
        if len(axes) >= 2:                 # several separate hole axes = bolt pattern without bolts -> fixed
            U("R11 bolt pattern", ga_, gb_)
            continue
        o, d = axes[0]
        joints.append(dict(g1=ga_, g2=gb_, kind="R", p=o, d=d, p2=o.copy(), d2=d.copy(),
                           R1_0=np.eye(3), R2_0=np.eye(3), label="推定銷軸 inferred pin", keys=[]))
        pins += 1
    log(f"R11 inferred pins: {pins}")
    # R10: a pair already joined by bearings moves about the bearing axis; other contact joints there are incidental
    bj = collections.defaultdict(list)
    for j in joints:
        if j["label"].startswith("軸承"):
            bj[frozenset((uf.f(j["g1"]), uf.f(j["g2"])))].append(j)
    incidental = []
    keep = []
    for j in joints:
        key = frozenset((uf.f(j["g1"]), uf.f(j["g2"])))
        if key in bj and not j["label"].startswith("軸承"):
            b0 = bj[key][0]
            same = abs(b0["d"] @ j["d"]) > np.cos(np.radians(2)) and np.linalg.norm(np.cross(j["p"] - b0["p"], b0["d"])) < 1.0
            if j["kind"] == "P" or not same:
                incidental.append(j)
                continue
        keep.append(j)
    joints = keep
    log(f"R10 incidental contacts dropped: {len(incidental)}")
    # R9: idle passengers (washers / shims) hanging on a single coaxial slip joint -> fixed to their seat
    for _ in range(3):
        deg = collections.Counter()
        for j in joints:
            deg[uf.f(j["g1"])] += 1
            deg[uf.f(j["g2"])] += 1
        keep = []
        for j in joints:
            a_, b_ = uf.f(j["g1"]), uf.f(j["g2"])
            if a_ == b_:
                continue
            leaf = [g for g in (a_, b_) if deg[g] == 1]
            other = {a_: b_, b_: a_}
            idle = j["kind"] == "R" and any(not any(x in bear_nodes for x in A_groups(g)) and
                                             (axisym(g, j["p"], j["d"]) or "crad" in j) and small_vs(g, other[g])
                                             for g in leaf)
            if idle:
                U("R9 idle washer", a_, b_)
                continue
            keep.append(j)
        joints = keep
    for j in joints:
        j["g1"], j["g2"] = uf.f(j["g1"]), uf.f(j["g2"])
    joints = [j for j in joints if j["g1"] != j["g2"]]
    joints = dedupe_revolutes(joints)
    # R12 (generic): coaxial connectors (pins, bushings): every joint of the body is a revolute about the same
    # axis and they reach >= 2 different neighbours -> its own spin is meaningless; attach it to one neighbour
    for _ in range(4):
        adj = collections.defaultdict(list)
        for j in joints:
            adj[j["g1"]].append(j)
            adj[j["g2"]].append(j)
        changed = False
        for gq, js_ in adj.items():
            if not js_ or any(j["kind"] != "R" for j in js_):
                continue
            d0, p0 = js_[0]["d"], js_[0]["p"]
            if not all(abs(j["d"] @ d0) > np.cos(np.radians(1)) and np.linalg.norm(np.cross(j["p"] - p0, d0)) < 0.5
                       for j in js_):
                continue
            nbrs = {j["g2"] if j["g1"] == gq else j["g1"] for j in js_}
            if len(nbrs) >= 2 and axisym(gq, p0, d0):
                U("R12 coaxial connector", gq, sorted(nbrs)[0])
                changed = True
                break
        if not changed:
            break
        for j in joints:
            j["g1"], j["g2"] = uf.f(j["g1"]), uf.f(j["g2"])
        joints = [j for j in joints if j["g1"] != j["g2"]]
    joints = dedupe_revolutes(joints)
    # R6 (generic): an axially free cylindrical fit inside a closed loop is an actuator / guide (keep);
    # a dead-end one is a press or keyed fit (fixed).
    # Not a named lead / ball screw: it sits in the frame's bosses and in the carriage's nut, two cylindrical
    # fits that close the loop only together, so taken one at a time the first looked like a dead end and the
    # screw was fused to the frame.  The lead screw step below decides those fits (support: revolute, nut: screw pair).
    lead_g = {uf.f(x) for x in range(N) if LEAD_RE.search(names[x]) and not re.search(r"nut|螺母|螺帽|block|座", names[x], re.I)}
    for _ in range(3):
        changed = False
        for j in c_pending:
            if j.get("decided"):
                continue
            a_, b_ = uf.f(j["g1"]), uf.f(j["g2"])
            if a_ == b_:
                j["decided"] = True
                continue
            adj = collections.defaultdict(set)
            for k in joints:
                adj[uf.f(k["g1"])].add(uf.f(k["g2"]))
                adj[uf.f(k["g2"])].add(uf.f(k["g1"]))
            seen, st = {a_}, [a_]
            while st:
                for q in adj[st.pop()] - seen:
                    seen.add(q)
                    st.append(q)
            if (a_ in lead_g) != (b_ in lead_g):
                j["g1"], j["g2"] = a_, b_
                joints.append(j)
            elif b_ in seen and fit_rad(j) < 1.6:     # header pins, M3 and smaller screws: fasteners, not guides
                U("R6 pin fit", a_, b_)                   # a rod or guide is never under 2 mm across
                suspect.append(("C→固定(細針壓入)", [], []))
            elif b_ in seen:
                j["g1"], j["g2"] = a_, b_
                j["label"] = "圓柱副（迴路內：推定致動器／導桿）"
                joints.append(j)
            else:
                U("R6 C-fit", a_, b_)
                suspect.append(("C→固定(軸向無限位)", [], []))
            j["decided"] = True
            changed = True
        if not changed:
            break
    # the user's "does not move": the whole body it ended up in is fused to the biggest body that touches it
    # (done last, when bearings, shafts and wheels have already been put together)
    if fix_set:
        for x_ in sorted(fix_set):
            nb_ = {}
            for a, b, _, _, _ in contacts:
                if uf.f(a) == uf.f(x_) and uf.f(b) != uf.f(x_):
                    nb_[uf.f(b)] = 1
                elif uf.f(b) == uf.f(x_) and uf.f(a) != uf.f(x_):
                    nb_[uf.f(a)] = 1
            if nb_:
                U("user fixed", x_, max(nb_, key=gsize))
            else:
                user_notes.append(f"{names[x_]}：沒有碰到其他零件，無法固定")
    for j in joints:
        j["g1"], j["g2"] = uf.f(j["g1"]), uf.f(j["g2"])
    joints = [j for j in joints if j["g1"] != j["g2"]]
    # what holds a hinged door or lid shut (a latch, a magnetic catch) is where it rests when closed, not a
    # second hinge: kept as a joint it locks the door in a loop and the door never opens
    swing_g = {uf.f(x) for ln_ in hinge_movers.lines for x in ln_}
    if swing_g:
        gnm = collections.defaultdict(list)
        for x in range(N):
            gnm[uf.f(x)].append(names[x])
        catch = lambda g: g not in swing_g and len(gnm[g]) <= 15 and any(CATCH.search(n) for n in gnm[g])   # the catch itself, not the frame it is on
        nj = len(joints)
        joints = [j for j in joints if not ((j["g1"] in swing_g and catch(j["g2"])) or (j["g2"] in swing_g and catch(j["g1"])))]
        if nj != len(joints):
            log(f"door / lid catches left as resting contacts: {nj - len(joints)}")
    # a lead screw turns about its own axis: a joint of it found a few degrees off (thread faces, a loose
    # coupling) is put on the screw's axis, otherwise three screws lifting one bed lock each other
    LEAD = re.compile(r"lead\s*screw|leadscrew|ball\s*screw|丝杆|絲桿|丝杠|絲槓|滚珠丝杠|滾珠螺桿|梯形丝杆|梯形絲桿", re.I)
    lead_ax = {}
    for x in range(N):
        if LEAD.search(names[x]) and not re.search(r"nut|螺母|螺帽|block|座", names[x], re.I):
            a_ = fasteners.part_axis(L, x)
            if a_ is None:                   # threads drawn as a helix: the long axis of the part
                V_ = np.unique(np.round(L.world_tris(x).reshape(-1, 3), 2), axis=0)
                if len(V_) < 3:
                    continue
                c_ = V_.mean(0)
                d_ = np.linalg.svd(V_ - c_, full_matrices=False)[2][0]
                a_ = {"o": c_, "d": d_}
            lead_ax.setdefault(uf.f(x), []).append(a_)
    snapped = 0
    for j in joints:
        if j["kind"] != "R":
            continue
        for gq in (j["g1"], j["g2"]):
            for a_ in lead_ax.get(gq, []):
                d0 = np.asarray(j["d"], float) / np.linalg.norm(j["d"])
                da = np.asarray(a_["d"], float) / np.linalg.norm(a_["d"])
                if abs(d0 @ da) > np.cos(np.radians(20)):           # every joint of the screw on one axis
                    da = da * np.sign(d0 @ da)
                    o = np.asarray(a_["o"], float)
                    p_ = o + ((np.asarray(j["p"], float) - o) @ da) * da     # nearest point on the screw axis
                    j["p"], j["d"] = p_, da
                    if "p2" in j:
                        j["p2"], j["d2"] = p_.copy(), da.copy()
                    snapped += 1
                    break
    if snapped:
        log(f"lead screw joints put on the screw axis: {snapped}")
    # the nut on a lead screw: the body it drives also slides on guides parallel to the screw (a Z carriage
    # on its rails, a table on its guide rods).  That joint is a screw pair: turning the screw by one
    # revolution moves the nut by the lead.  Lead from the name (T8x8, Tr8x2, SFU1605 ...) or 8 mm.
    # (a guide is a slide of that body against anything but the screw itself, on its own axis beside the
    #  screw: rails, or round rods in linear bearings as on a printer's Z; a bearing or coupling the screw
    #  turns in is on the screw's own axis and is no guide)
    slide_dirs = collections.defaultdict(list)
    for j in joints:
        if j["kind"] in ("P", "C") and j["g1"] not in lead_ax and j["g2"] not in lead_ax:
            d_ = np.asarray(j["d"], float) / np.linalg.norm(j["d"])
            slide_dirs[j["g1"]].append((d_, np.asarray(j["p"], float), j["kind"]))
            slide_dirs[j["g2"]].append((d_, np.asarray(j["p"], float), j["kind"]))
    nh = nr = 0
    gcount = collections.Counter(uf.f(x) for x in range(N))
    frame_root = max(gcount, key=gcount.get) if gcount else None      # the machine frame holds the screw
    for j in joints:
        if j["kind"] not in ("R", "C"):
            continue
        for gs, gn in ((j["g1"], j["g2"]), (j["g2"], j["g1"])):
            if gs not in lead_ax or gn in lead_ax or gn == frame_root:
                continue
            d_ = np.asarray(j["d"], float) / np.linalg.norm(j["d"])
            p_ = np.asarray(j["p"], float)
            if not any(abs(d_ @ e) > np.cos(np.radians(5)) and (k_ == "P" or np.linalg.norm(np.cross(q_ - p_, d_)) > 3.0)
                       for e, q_, k_ in slide_dirs.get(gn, [])):
                continue
            lead = lead_of(" ".join(names[x] for x in range(N) if uf.f(x) == gs))
            j["kind"] = "H"
            j["pitch"] = lead / (2 * np.pi) * (1.0 if gs == j["g1"] else 1.0)
            j["label"] = f"螺桿螺帽 lead screw（導程 {lead:g} mm）"
            nh += 1
            break
        else:
            # the screw in its bearings, coupling, pulley: it turns there, it does not slide out
            if j["kind"] == "C" and (j["g1"] in lead_ax) != (j["g2"] in lead_ax):
                j["kind"], j["label"] = "R", "旋轉副 revolute（螺桿支撐）"
                nr += 1
    if nr:
        log(f"lead screw supports (cylindrical -> revolute): {nr}")
    if nh:
        log(f"lead screw nuts (screw pairs): {nh}")
    nk = 0
    for cp in cam_pairs:
        g1_, g2_ = uf.f(cp["cam"]), uf.f(cp["fol"])
        if g1_ != g2_:
            joints.append(cams.make_joint(cp, g1_, g2_))
            nk += 1
    if nk:
        log(f"cam joints: {nk}")
    log(f"joints {len(joints)}  resting {len(resting)}  other {len(other)}  fasteners merged {nf}")

    groups = collections.defaultdict(list)
    for x in range(NN):
        groups[uf.f(x)].append(x)
    for x_ in sorted(free_set):                       # tell the user when "movable" found no way to move
        r_ = uf.f(x_)
        if not any(r_ in (j["g1"], j["g2"]) for j in joints):
            user_notes.append(f"{names[x_]}：找不到可轉動或滑動的圓孔／軸配合，還是無法判斷它怎麼動")
    if free_set or fix_set or same_lists:
        log(f"user corrections: movable {len(free_set)}, fixed {len(fix_set)}, one body {len(same_lists)}; notes {len(user_notes)}")
    # merge duplicate joints between the same pair if they are coaxial (two bearings on one shaft etc.)
    return dict(user_notes=user_notes, res_keys=res_keys0, merge_why=merge_why, fasteners=fast_nodes, screw_cands=screw_cands, incidental=incidental, merge_log=merge_log, uf=uf, groups=groups, joints=joints, resting=resting, other=other, bear=bear, suspect=suspect,
                node_name=node_name, NN=NN, N=N)


def free_small_locks(L, A, js, comp, ground, poses, Lsc, null, log=print, belts=None):
    """A small loose part touching two big bodies (an alignment tool left in the assembly, an end-stop
    plunger pressed by the bed) can tie them together and lock a whole axis.  A joint of such a small part
    whose removal frees two or more motions is dropped: the part then just rides with the other body."""
    N = A["N"]
    groups = A["groups"]

    def size(g):
        xs = [x for x in groups[g] if x < N]
        return float(np.linalg.norm(L.hi[xs].max(0) - L.lo[xs].min(0))) if xs else 0.0
    nb = collections.defaultdict(list)
    for k, j in enumerate(js):
        nb[j["g1"]].append(k)
        nb[j["g2"]].append(k)
    sz = {g: size(g) for g in comp}
    drop = set()
    base = len(null)
    for g in comp:
        if g == ground or len(nb[g]) < 2 or len([x for x in groups[g] if x < N]) > 4:
            continue
        others = [js[k]["g2"] if js[k]["g1"] == g else js[k]["g1"] for k in nb[g]]
        if sz[g] > 0.25 * min(sz[o] for o in others):
            continue
        for k in nb[g]:
            if k in drop:
                continue
            trial = [j for i, j in enumerate(js) if i not in drop and i != k]
            n2 = mobility(trial, comp, ground, poses, Lsc, belts)
            if len(n2) >= base + 2:
                drop.add(k)
                base = len(n2)
                log(f"small part no longer locks the machine: {gname(A, g)}")
                break
    if not drop:
        return js, null
    js = [j for i, j in enumerate(js) if i not in drop]
    return js, mobility(js, comp, ground, poses, Lsc, belts)


def mechanisms(L, A, log=print):
    joints, groups = A["joints"], A["groups"]
    uf_f = A["uf"].f
    tri = lambda g: sum(len(L.mesh[L.inst[x][2]][1]) for x in groups[g] if x < A["N"])
    adj = collections.defaultdict(set)
    for j in joints:
        adj[j["g1"]].add(j["g2"])
        adj[j["g2"]].add(j["g1"])
    # belt drives couple the bodies a belt runs over (motor pulley -> carriage, CoreXY)
    try:
        import belts as _belts
        drives = _belts.detect(L, A, joints, log)
    except Exception as e:                      # never let a belt the reader cannot follow stop the analysis
        log(f"belt drives skipped: {type(e).__name__}: {e}")
        drives = []
    for bd in drives:
        gs = sorted(bd["groups"])
        for g_ in gs[1:]:
            adj[gs[0]].add(g_)
            adj[g_].add(gs[0])
    A["belt_drives"] = drives
    seen, mechs = set(), []
    for g0 in list(adj):
        if g0 in seen:
            continue
        comp, st = {g0}, [g0]
        while st:
            for q in adj[st.pop()] - comp:
                comp.add(q)
                st.append(q)
        seen |= comp
        comp = sorted(comp)
        inside = {x for g in comp for x in groups[g]}
        ext = collections.Counter()
        for (i, k) in A["res_keys"]:
            for a_, b_ in ((i, k), (k, i)):
                if a_ in inside and b_ not in inside:
                    ext[uf_f(a_)] += 1
        lowy = lambda g: min(L.lo[x][1] for x in groups[g] if x < A["N"]) if any(x < A["N"] for x in groups[g]) else 1e9
        ground = min(comp, key=lambda g: (round(lowy(g), 0), -ext[g]))   # closest to the floor (y up)
        js = [j for j in joints if j["g1"] in comp]
        # slides drawn a hair out of parallel (three Z rails, two Y rails) would only let the bodies move a
        # few mm before the guides bind: rails within 1 degree of each other run exactly parallel
        # (lead screws and the joints they turn in belong to the same set: a screw a hair off the rails
        # pushes the bed sideways as it lifts it)
        screws = {g_ for j in js if j["kind"] == "H" for g_ in (j["g1"], j["g2"])}
        ps = [j for j in js if j["kind"] in ("P", "H")]
        used = set()
        for a_ in range(len(ps)):
            if a_ in used:
                continue
            da = np.asarray(ps[a_]["d"], float)
            grp = [a_]
            for b_ in range(a_ + 1, len(ps)):
                if b_ not in used and abs(da @ np.asarray(ps[b_]["d"], float)) > np.cos(np.radians(1.0)):
                    grp.append(b_)
            if len(grp) > 1:
                acc = sum(np.sign(da @ np.asarray(ps[k]["d"], float)) * np.asarray(ps[k]["d"], float) for k in grp)
                acc /= np.linalg.norm(acc)
                for k in grp:
                    sg = np.sign(acc @ np.asarray(ps[k]["d"], float))
                    ps[k]["d"] = sg * acc
                    if "d2" in ps[k]:
                        ps[k]["d2"] = sg * acc
                    used.add(k)
        poses = {g: (np.eye(3), np.zeros(3)) for g in comp}
        pts = np.vstack([j["p"] for j in js])
        Lsc = max(np.ptp(pts, 0).max(), 50.0)
        cs = set(comp)
        bch = [ch for bd in drives if bd["groups"] <= cs for ch in bd["chains"]]
        null = mobility(js, comp, ground, poses, Lsc, bch)
        js, null = free_small_locks(L, A, js, comp, ground, poses, Lsc, null, log, bch)
        modes = []
        for v in null:
            tw = v.reshape(-1, 6)
            mag = np.linalg.norm(tw[:, :3], axis=1) * Lsc + np.linalg.norm(tw[:, 3:], axis=1)
            modes.append([comp[k] for k in np.nonzero(mag > 1e-6 * mag.max())[0]])
        mechs.append(dict(groups=comp, ground=ground, joints=js, dof=len(null), null=null, modes=modes, Lsc=Lsc,
                          belts=bch, belt_parts=[bd["belt"] for bd in drives if bd["groups"] <= cs]))
    return mechs


def gname(A, g, k=3):
    c = collections.Counter(A["node_name"][x].split("_默认")[0][:22] for x in A["groups"][g])
    return "、".join(f"{n}×{m}" if m > 1 else n for n, m in c.most_common(k)) + (" …" if len(c) > k else "")


if __name__ == "__main__":
    L, res = load(sys.argv[1])
    A = analyze(L, res)
    M = mechanisms(L, A)
    pickle.dump((A, M), open(f"{sys.argv[1]}/mech.pkl", "wb"))
    kinds = collections.Counter(j["kind"] for j in A["joints"])
    print("joint kinds", dict(kinds))
    print("mechanisms", len(M), "DOF histogram", dict(collections.Counter(m["dof"] for m in M)))
    for m in sorted(M, key=lambda m: -len(m["groups"]))[:25]:
        print(f"\n機構: {len(m['groups'])} 群組, {len(m['joints'])} 關節, 自由度 {m['dof']}")
        print("   固定端:", gname(A, m["ground"]))
        for g in m["groups"]:
            if g != m["ground"]:
                print("   動件:", gname(A, g))

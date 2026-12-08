"""Pneumatic cylinders: catalogue model numbers (AirTAC, CKD, Festo, a few SMC) and cylinders known by shape alone.

A cylinder is a slide that is driven: the rod (or the plate / table of a guided or slide cylinder) moving
in its body.  It is known by
  * the model number on the body (or on the rod): series, bore and stroke, e.g. AirTAC SC63X300S,
    MAL20X100, TN16X50S, HLQ16X50SA; CKD SCA2-00-63B-300, SSD-L-32-50, STG-M-20-50, LCR-16-50;
    Festo DSBC-50-50-PPSA-N3, ESNU-20-40-P-A, DGSL-12-30;
  * or, without any name, its shape: a rod sliding in a bore that is closed at its far end (a blind bore,
    the cylinder's rear cover) and coming out of the body at one end only.  A guide rod passes through its
    bushing, a pin in a blind hole is short; a cylinder bore is long or holds a piston.

Stroke: from the model number; else estimated from the shape (`geometry`): the rod can go back until its
inner end (or piston) meets the bottom of the bore, and out until only a guide length (one rod diameter
twice over) is left in the body.  An estimate is marked as one.
"""
import re
import numpy as np

BORES = {4, 6, 8, 10, 12, 16, 20, 25, 32, 40, 50, 63, 80, 100, 125, 140, 160, 180, 200, 250, 300, 320}

# series -> kind ('rod': piston rod cylinder, 'guided': twin rod / guide rod plate, 'slide': slide table)
AIRTAC = {
    "rod": "SC SCJ SCD SCT SU SUJ SI SIJ SE SEJ MA MAL MAC MAJ MAR MI MF MBL PB PBR PBJ ACQ ACQS ACQD ACQJ ACE ACP "
           "SDA SDAS SDAD SDAJ SDAT SDAK JSI JSC CSA MD MDJ".split(),
    "guided": "TN TR TCL TCM TCH TWH TWA".split(),
    "slide": "HLQ HLH HLS HLF HLA".split(),
}
SMC = {"rod": "CQ2 CDQ2 CJ2 CDJ2 CM2 CDM2 CP96 C96 MB CQS".split(), "guided": "MGP MGQ MGJ CXS CXSM".split(),
       "slide": "MXS MXQ MXH".split()}
CKD = {
    "rod": "SCA2 SCA3 SCM SCG SCS SCW CMK2 CMA2 SSD SSD2 SRL3 SRG3 JSC3 JSG MDC2 MDV CMGK SCPD3 SCPS3 SCPG3".split(),
    "guided": "STG STS STL STK STR2 SSG".split(),
    "slide": "LCR LCG LCM LCS LCX LCY LCW".split(),
}
OTHER = {"guided": ["STM", "TDA", "TC-L"]}
# Festo: SERIES-BORE-STROKE (DSBC-50-50-PPSA-N3, ESNU-20-40-P-A, DNC-40-20, DSN-8-20-P, EG-6-25)
FESTO = {
    "rod": "DSBC DSBG DSBF DNC DNCB DNG DSNU DSN ESNU ESN DSW ADN AEN ADVU AEVU ADVC AEVC ADVUL AEVUL EG EGZ "
           "DFK DZF DZH DMM DPDM DPZJ".split(),
    "guided": "DFM DFC DPZ ADNGF DGRF DFPI".split(),
    "slide": "DGSL SLT SLS SLF SLE SLM".split(),
}


def _alt(*tables):
    s = sorted({x for t in tables for v in t.values() for x in v}, key=len, reverse=True)
    return "|".join(re.escape(x) for x in s)


KIND = {}
for t in (AIRTAC, SMC, OTHER, CKD, FESTO):
    for k, v in t.items():
        for x in v:
            KIND[x] = k
# AirTAC / SMC style: SERIES[letters]BOREx STROKE (SC63X300S, MAL20X100, TN16X50S, CDQ2B32-50 is SMC dash style)
_XSTYLE = re.compile(r"(?<![A-Z0-9])(" + _alt(AIRTAC, SMC, OTHER) + r")[A-Z]{0,2}[\s_-]*(\d{1,3})\s*[xX×*]\s*(\d{1,4})(?!\d)")
_SMCDASH = re.compile(r"(?<![A-Z0-9])(" + _alt(SMC) + r")[A-Z]{0,2}(\d{1,3})-(\d{1,4})(?!\d)")
# CKD style: SERIES-opt-...-BORE[letter]-STROKE
_CKD = re.compile(r"(?<![A-Z0-9])(" + _alt(CKD) + r")((?:-[A-Z0-9]{1,5})+)")
_FESTO = re.compile(r"(?<![A-Z0-9])(" + _alt(FESTO) + r")-(\d{1,3})-(\d{1,4})(?![\d.])")
_TOK_B = re.compile(r"^(\d{1,3})[A-Z]{0,2}$")
_TOK_S = re.compile(r"^(\d{1,4})[A-Z]{0,3}$")
WORDS = re.compile(r"cylinder|氣壓缸|气压缸|氣缸|气缸|油壓缸|油压缸|電動缸|电动缸|actuator|致動器|致动器|滑台气缸|滑台氣缸", re.I)


def parse(name):
    """model number in a part name -> dict(series, kind, bore, stroke) or None"""
    n = str(name).upper()
    for rx in (_XSTYLE, _SMCDASH, _FESTO):
        for m in rx.finditer(n):
            ser, bore, st = m.group(1), int(m.group(2)), float(m.group(3))
            if bore in BORES and 0 < st <= 3000:
                return dict(series=ser, kind=KIND.get(ser, "rod"), bore=bore, stroke=st)
    for m in _CKD.finditer(n):
        toks = m.group(2).strip("-").split("-")
        for a, b in zip(toks, toks[1:]):
            ma, mb = _TOK_B.match(a), _TOK_S.match(b)
            if ma and mb and int(ma.group(1)) in BORES and 0 < float(mb.group(1)) <= 3000:
                return dict(series=m.group(1), kind=KIND.get(m.group(1), "rod"), bore=int(ma.group(1)),
                            stroke=float(mb.group(1)))
    return None


# a part named after the cylinder it holds: 气缸固定板, cylinder bracket (the word alone is no cylinder then)
MOUNT = re.compile(r"固定|安装|安裝|连接|連接|支架|支座|座|板|架|bracket|mount|plate|clevis|耳环|耳環|接头|接頭|cover|罩", re.I)


def named(name):
    """a cylinder by its name: a model number, or the word without a mounting word next to it"""
    n = str(name)
    return parse(n) is not None or (bool(WORDS.search(n)) and not MOUNT.search(n))


def stroke_of(names):
    for n in names:
        p = parse(n)
        if p:
            return p["stroke"]
    return None


def long_axis(V):
    """principal (longest) direction of a point cloud"""
    c = V.mean(0)
    _, S, Vt = np.linalg.svd(V - c, full_matrices=False)
    return Vt[0], (S[0] / max(S[1], 1e-9))


# ----------------------------------------------------------------- by shape
def _verts(L, xs):
    out = [L.world_tris(x).reshape(-1, 3) for x in xs]
    return np.vstack(out) if out else np.zeros((0, 3))


def _tris(L, xs):
    out = [L.world_tris(x) for x in xs]
    return np.vstack(out) if out else np.zeros((0, 3, 3))


def _planes(L, xs, p, d):
    """axial positions of the exact plane faces across the axis (piston faces, covers): mesh vertices are
    no good there, a facet of a round face can run up to a millimetre past the face's edge"""
    out = []
    for x in xs:
        _, _, r, M = L.inst[x]
        R, t = M[:3, :3], M[:3, 3]
        for f in L.mesh[r][2]:
            if f["kind"] == "plane" and abs(abs((R @ f["ez"]) @ d) - 1) < 1e-3:
                out.append(float((R @ f["o"] + t - p) @ d))
    return np.asarray(out)


def _axis_hits(T, p, d, t0, t1, r=0.0):
    """axial positions where triangles T cross the axis line p + t d, t in [t0, t1] (optionally also lines
    offset by r: a bore bottom with a centre hole still closes the bore)"""
    out = []
    offs = [np.zeros(3)]
    if r > 0:
        e1 = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 1.0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(d, e1)
        offs += [r * e1, -r * e1, r * e2, -r * e2]
    for o in offs:
        P0 = p + o + t0 * d
        D = (t1 - t0) * d
        lo, hi = np.minimum(P0, P0 + D) - 1e-6, np.maximum(P0, P0 + D) + 1e-6
        Tk = T[np.all((T.max(1) >= lo) & (T.min(1) <= hi), 1)]
        if not len(Tk):
            continue
        e1_, e2_ = Tk[:, 1] - Tk[:, 0], Tk[:, 2] - Tk[:, 0]
        pv = np.cross(D, e2_)
        det = np.einsum("ij,ij->i", e1_, pv)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1), 0)
        sv = P0 - Tk[:, 0]
        u = np.einsum("ij,ij->i", sv, pv) * inv
        qv = np.cross(sv, e1_)
        v = np.einsum("ij,ij->i", D[None, :].repeat(len(Tk), 0), qv) * inv
        t = np.einsum("ij,ij->i", e2_, qv) * inv
        k = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t >= 0) & (t <= 1)
        out.extend(t0 + t[k] * (t1 - t0))
    return np.asarray(out)


def contact_axes(L, res, j):
    """the round contact faces' own axes along the joint: [(point, unit dir, smallest radius)]; a twin-rod
    slide has one per rod (the joint's own point lies between them)"""
    d = np.asarray(j["d"], float)
    d = d / np.linalg.norm(d)
    axes = []
    for k in j.get("keys", []):
        c = res.get(k)
        if not c or len(k) != 2:
            continue
        for i, fs in ((k[0], c.get("faces_i", [])), (k[1], c.get("faces_j", []))):
            if i >= len(L.inst):
                continue
            _, _, r, M = L.inst[i]
            info = L.mesh[r][2]
            R, t = M[:3, :3], M[:3, 3]
            for f in fs:
                fi = info[f]
                if fi["kind"] != "cylinder":
                    continue
                e = R @ fi["ez"]
                if abs(abs(e @ d) - 1) > 1e-3:
                    continue
                o = R @ fi["o"] + t
                rad = float(fi.get("r", 0))
                for a_ in axes:
                    if np.linalg.norm(np.cross(o - a_[0], d)) < 0.1:
                        a_[2] = min(a_[2], rad)
                        a_[3] = max(a_[3], rad)
                        a_[4].add(int(i))
                        break
                else:
                    axes.append([o, d, rad, rad, {int(i)}])
    return [tuple(a_) for a_ in axes if a_[2] > 0.3]


def geometry(L, A, j, res):
    """a rod in a blind bore, out at one end only: dict(barrel=g, rod=g, d (unit, from the body out along the
    rod), retract, extend (estimates, mm, from the pose as drawn), piston) or None"""
    best = None
    for p, d, rc, rmax, insts in contact_axes(L, res, j):
        r_ = _geometry_axis(L, A, j, p, d, rc, rmax, insts)
        if r_ is not None and (best is None or r_["engaged"] > best["engaged"]):
            best = r_
    return best


def _geometry_axis(L, A, j, p, d, rc, rmax, insts):
    N = A["N"]
    uf = A["uf"]
    groups = A["groups"]
    best = None
    for gb, gr in ((j["g1"], j["g2"]), (j["g2"], j["g1"])):
        # only the parts with round faces on this axis: the body's frame, plate or slot walls next to the
        # bore are no part of the barrel
        xb = [x for x in groups.get(uf.f(gb), groups.get(gb, [])) if x < N and x in insts]
        xr = [x for x in groups.get(uf.f(gr), groups.get(gr, [])) if x < N]
        if not xb or not xr:
            continue
        Vb, Vr = _verts(L, xb), _verts(L, xr)
        def radial(V):
            q = V - p
            t = q @ d
            return t, np.linalg.norm(q - np.outer(t, d), axis=1)
        tb, rb = radial(Vb)
        tr_, rr_ = radial(Vr)
        near_b = rb <= rmax + 0.6
        core_r = rr_ <= rc + 0.6
        if near_b.sum() < 3 or core_r.sum() < 3:
            continue
        b_lo, b_hi = float(tb[near_b].min()), float(tb[near_b].max())
        r_lo, r_hi = float(tr_[core_r].min()), float(tr_[core_r].max())
        for sgn in (1.0, -1.0):
            # rod out past the body's +end, inner end inside the body
            if sgn > 0:
                out_, in_, mouth, back = r_hi - b_hi, r_lo - b_lo, b_hi, b_lo
            else:
                out_, in_, mouth, back = b_lo - r_lo, b_hi - r_hi, -b_lo, -b_hi
            if out_ < 1.0 or in_ < 0.5:
                continue
            dd = sgn * d
            # the rod's inner end (a piston's back face if there is one) inside the body
            wide = (rr_ <= 3.0 * rc + 2.0) & (tr_ >= b_lo - 0.5) & (tr_ <= b_hi + 0.5)
            inner = float(tr_[wide].min()) if sgn > 0 else float(tr_[wide].max())
            # a rod is solid: its inner end (or piston) closes the axis; read the other way round (the body
            # as the rod) the "inner end" would be the open mouth of the bore
            Tr = _tris(L, xr)
            if not len(_axis_hits(Tr, p, d, inner - 0.5, inner + 0.5)):
                continue
            Tb = _tris(L, xb)
            seg0, seg1 = (b_lo - 1.0, inner + 0.05) if sgn > 0 else (inner - 0.05, b_hi + 1.0)
            hits = _axis_hits(Tb, p, d, seg0, seg1, r=0.5 * rc)
            if not len(hits):
                continue                                      # bore open at the back: a bushing, not a cylinder
            bottom = float(hits.max()) if sgn > 0 else float(hits.min())
            retract = abs(inner - bottom)
            eng = abs(mouth * sgn - inner) if sgn > 0 else abs(-mouth - inner)
            # the rod's radius where it leaves the body vs its biggest radius inside: a piston
            q = Vr - p
            t_ = q @ d
            r_ = np.linalg.norm(q - np.outer(t_, d), axis=1)
            inside = (t_ - inner) * sgn > 0.2
            inside &= (t_ * sgn) < (mouth - 0.5)
            rmax_in = float(r_[inside & (r_ <= 3.0 * rc + 2.0)].max()) if (inside & (r_ <= 3.0 * rc + 2.0)).any() else 0.0
            at_mouth = np.abs(t_ * sgn - mouth) < 3.0
            r_mouth = float(np.median(r_[at_mouth & (r_ <= 3.0 * rc + 2.0)])) if (at_mouth & (r_ <= 3.0 * rc + 2.0)).any() else rc
            piston = rmax_in > r_mouth + 0.5
            rod_d = 2.0 * min(r_mouth, rc)
            if not piston and eng + retract < 3.0 * rod_d:
                continue                                      # short: a pin in a blind hole
            guide = 2.0 * rod_d
            extend = max(0.0, eng - guide)
            if piston:
                # exact: the piston runs between the ends of the bore (rear cover, front cover)
                bore_v = np.abs(rb - rmax) < 0.6
                pis = inside & (r_ > r_mouth + 0.5) & (r_ <= rmax + 0.6)
                if bore_v.sum() >= 3 and pis.sum() >= 3:
                    # (back: the inner end to the bottom found above; out: the piston's front face to the
                    #  end of the bore surface, the front cover's inner face; both on exact planes if any)
                    pf = float((t_[pis] * sgn).max())
                    be = float((tb[bore_v] * sgn).max())
                    pr = _planes(L, xr, p, d) * sgn
                    pr = pr[(pr > inner * sgn + 0.2) & (pr < pf + 1.5)]
                    if len(pr):
                        pf = float(pr.max())
                    pb = _planes(L, xb, p, d) * sgn
                    pb = pb[(pb > pf + 0.05) & (pb < be + 1.5)]
                    if len(pb):
                        be = float(pb.min())
                    extend = max(0.0, be - pf)
            cand = dict(barrel=gb, rod=gr, d=dd, retract=retract, extend=extend, piston=bool(piston),
                        bore=float(rmax_in if piston else rc), engaged=eng)
            if best is None or eng > best["engaged"]:
                best = cand
    return best

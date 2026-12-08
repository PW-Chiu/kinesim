"""What is the workpiece?

By name (桶 / drum / barrel / 工件; bottles, jars, cans and, on a line with bottles, their caps) as before, and now also by structure: a part that only rests by gravity on
several parallel conveyor rollers (a pallet, a box, a drum under any name).  The user can add or remove names
in overrides.json ("workpiece": [...], "not_workpiece": [...]).
"""
import json
import os
import re
import numpy as np

# containers a filling line carries: bottles (şişe in Turkish files), jars, vials, cans.  Not the machine parts
# named after them: bottle holder, 瓶座, can guide ...
_HOLD = r"(?![\s_-]*(?:holder|stand|guide|clamp|grip|plate|seat|rail|support|table|star|screw|pusher|stop|座|架|夹|夾|托|台|盘|盤|导|導|爪|拨|撥|推|挡|擋|定位))"
BASE = re.compile(r"桶(?!轮)|barrel|drum|工件|(?:bottle|vial|\bjars?\b|\bcans?\b|preform|şişe|\bsise\b|瓶子?|罐子?(?!装|裝))" + _HOLD, re.I)
# a cap / lid is product too, but only on a line that has bottles (an end cap of a tube is no workpiece)
CAP = re.compile(r"^\s*(?:bottle[\s_-]*)?(?:caps?|lids?|kapak|瓶蓋|瓶盖|盖子|蓋子)\s*(?:\d+)?\s*$", re.I)
UP = np.array([0.0, 1.0, 0.0])


class Matcher:
    """drop-in for the old WORKPIECE regex"""
    def __init__(self, extra=(), minus=()):
        self.extra, self.minus = set(extra), set(minus)

    def search(self, name):
        if name in self.minus:
            return None
        return True if name in self.extra else BASE.search(name)


def detect(L, res, fast_re=None):
    """names of parts carried by rollers: bottom resting on >= 3 parallel horizontal cylinders at one height"""
    N = len(L.inst)
    sup = {}
    for (a, b), c in res.items():
        if a >= N or b >= N or c.get("fa") is None or c.get("fb") is None:
            continue
        # contact samples lying on the *other* part's surface carry that part's face ids
        for me, other, P, Nn, fo in ((a, b, c.get("Pb"), c.get("Nb"), c["fb"]), (b, a, c["P"], c["N"], c["fa"])):
            if P is None or len(P) == 0 or len(fo) != len(P):
                continue
            size = L.hi[me] - L.lo[me]
            if np.linalg.norm(size) < 150 or (fast_re is not None and fast_re.search(L.names[me])):
                continue
            h = P @ UP
            low = h < (L.lo[me] @ UP) + max(15.0, 0.12 * (size @ UP))
            vert = np.abs(Nn @ UP) > 0.7
            k = low & vert
            if k.sum() < 3:
                continue
            _, _, r_, M_ = L.inst[other]
            info = L.mesh[r_][2]
            R_, t_ = M_[:3, :3], M_[:3, 3]
            for f in np.unique(np.asarray(fo)[k]):
                f = int(f)
                if not (0 <= f < len(info)) or info[f]["kind"] != "cylinder":
                    continue
                d = R_ @ info[f]["ez"]
                if abs(d @ UP) > 0.2 or not (8.0 <= info[f].get("r", 0) <= 120.0):
                    continue
                o = R_ @ info[f]["o"] + t_
                top = float(o @ UP + info[f]["r"])
                if abs(top - float(L.lo[me] @ UP)) > 6.0:          # the part sits on top of this cylinder
                    continue
                e = np.cross(d, UP)
                sup.setdefault(me, []).append((round(float(o @ e) / 5.0), round(top / 5.0), tuple(np.round(np.abs(d), 2)), other))
    out = set()
    for me, lst in sup.items():
        by_dir = {}
        for pos, top, d, other in lst:
            by_dir.setdefault((d, top), set()).add((pos, other))
        best = max(by_dir.values(), key=len)
        if len({p for p, _ in best}) >= 3 and len({o for _, o in best}) >= 2:
            out.add(L.names[me])
    return out


def install(wd, L=None, res=None, overrides=None):
    """work out the workpiece names for this job (cached in workpieces.json) and switch every module to them"""
    path = os.path.join(wd, "workpieces.json")
    names = None
    if os.path.exists(path):
        try:
            names = set(json.load(open(path, encoding="utf-8")))
        except Exception:
            names = None
    if names is None:
        names = set()
        if L is not None and res is not None:
            try:
                from mechanism import FASTENER
                names = detect(L, res, FASTENER)
            except Exception:
                names = set()
            if any(BASE.search(n) for n in L.names):
                names |= {n for n in L.names if CAP.search(n)}
            try:
                json.dump(sorted(names), open(path, "w", encoding="utf-8"), ensure_ascii=False)
            except OSError:
                pass
    ov = overrides or {}
    m = Matcher(names | set(ov.get("workpiece", ())), ov.get("not_workpiece", ()))
    import assess
    import analyze_layout
    assess.WORKPIECE = m
    analyze_layout.WORKPIECE = m
    return m

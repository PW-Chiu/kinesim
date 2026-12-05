"""Structural treatment of screws, nuts and washers.

A fastener is not "a thing that locks whatever it touches". Kinematically one screw is a pin with a head:
it stops the parts it clamps from sliding (friction under the head) and from leaving the axis, but it cannot
stop them turning about its own axis.  So every fastener axis is turned into a revolute constraint with axial
retention between the parts it joins:

    * two parts joined by two or more screw axes        -> no freedom left -> rigid (found by the normal
                                                           zero-dof rule from the combined constraints)
    * two parts joined by one screw axis and a keyed fit -> rigid, same reason
    * two parts joined by one screw axis only           -> a possible pivot about that screw (door on a
                                                           screw pin, latch, lever).  The sweep then shows how
                                                           far it can really turn.

Which part is a screw is taken from the name when there is one, otherwise from the shape (head + shank on
one axis with a hex / socket drive).  What the screw *does* is never taken from the name.
"""
import collections
import re
import numpy as np
from mechanism import FASTENER

PIN_PTS = 96
CLAMP_WITHOUT_CONTACT = False     # experimental: also catches panels that merely overlap a T-nut footprint


_AX = {}


def _rep_axis(L, r):
    """dominant cylinder axis of a part in its own frame (cached per design)"""
    key = (id(L.mesh), r)
    if key in _AX:
        return _AX[key]
    V, _, surfs = L.mesh[r][0], L.mesh[r][1], L.mesh[r][2]
    cy = [(f["o"], f["ez"], f["r"]) for f in surfs if f["kind"] == "cylinder" and f.get("r", 0) > 0.3]
    out = None
    if cy:
        O = np.array([c[0] for c in cy]); D = np.array([c[1] for c in cy])
        best, cnt = 0, -1
        for k in range(min(len(cy), 400)):
            par = np.abs(np.abs(D @ D[k]) - 1) < 1e-4
            near = np.linalg.norm(np.cross(O - O[k], D[k]), axis=1) < 0.05
            c = int((par & near).sum())
            if c > cnt:
                best, cnt, mem = k, c, par & near
        o, d = O[best], D[best]
        a = (V - o) @ d
        rad = np.linalg.norm((V - o) - np.outer(a, d), axis=1)
        rr = [cy[k][2] for k in np.nonzero(mem)[0]]
        flats = sum(1 for f in surfs if f["kind"] == "plane" and abs(f["ez"] @ d) < 0.05)
        out = dict(o=o, d=d, rmin=min(rr), rmax=max(rr), a0=float(a.min()), a1=float(a.max()), lat=float(rad.max()),
                   nco=len(rr), ncyl=len(cy), flats=flats, nfaces=len(surfs))
    _AX[key] = out
    if len(_AX) > 20000:
        _AX.clear()
    return out


def part_axis(L, i):
    """dominant cylinder axis of a part: (o, d, rmin, rmax, a0, a1) in world space, or None"""
    _, _, r, M = L.inst[i]
    ax = _rep_axis(L, r)
    if ax is None:
        return None
    R, t = M[:3, :3], M[:3, 3]
    out = dict(ax)
    out["o"], out["d"] = R @ ax["o"] + t, R @ ax["d"]
    return out


def screw_like(L, i, ax=None):
    """shape test for an unnamed screw: head and shank on one axis, compact around it, with a drive
    (hex socket, slot or hex head = flat faces parallel to the axis).  Plain rods and shafts do not pass."""
    ax = ax or part_axis(L, i)
    if ax is None or ax["nco"] < 2 or ax["nco"] < ax["ncyl"]:
        return False
    if not (0.7 <= ax["rmin"] <= 4.2) or not (1.35 <= ax["rmax"] / ax["rmin"] <= 2.6):
        return False
    length = ax["a1"] - ax["a0"]
    if not (2.0 * ax["rmin"] <= length <= 90.0) or ax["lat"] > ax["rmax"] * 1.2 + 0.3:
        return False
    return ax["flats"] >= 2 and ax["nfaces"] <= 80


def find_fasteners(L, N, node_name):
    fast = {}
    for i in range(N):
        named = bool(FASTENER.search(node_name[i]))
        if not named and np.linalg.norm(L.hi[i] - L.lo[i]) > 120:
            continue
        ax = part_axis(L, i)
        if named or screw_like(L, i, ax):
            fast[i] = ax
    return fast


def _balanced(P, ax):
    """do the contact points sit around the axis (a hole, or a seat under a head), not beside it?"""
    q = P - ax["o"]
    u = q - np.outer(q @ ax["d"], ax["d"])
    n = np.linalg.norm(u, axis=1)
    ok = n > 1e-6
    if ok.sum() < 6:
        return ok.sum() == 0 and len(P) >= 6
    return np.linalg.norm((u[ok] / n[ok, None]).mean(0)) < 0.6


def pin_points(o, d, a0, a1, r):
    """contact-like points of a revolute joint with axial retention about (o, d)"""
    d = d / np.linalg.norm(d)
    e1 = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    mid, half = (a0 + a1) / 2, max((a1 - a0) * 0.3, 1.5)
    n = PIN_PTS // 3
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.outer(np.cos(th), e1) + np.outer(np.sin(th), e2)
    P = np.vstack([o + (mid - half) * d + r * ring, o + (mid + half) * d + r * ring, o + mid * d + r * ring])
    Nn = np.vstack([ring, ring, np.tile(d, (n, 1))])
    return P, Nn


def clamped_parts(L, N, mem, ax, a0, a1, fast, cand_cache, gap=1.5):
    """parts squeezed by a nut that is drawn with clearance (a drop-in T-nut inside an extrusion slot does
    not touch the slot lips in the CAD): whatever lies under the nut footprint within `gap` mm of the nut
    face that looks toward the screw head."""
    o, d = ax["o"], ax["d"]
    mid = (a0 + a1) / 2
    out = []
    e1 = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(d, e1)
    for nut in mem:
        A_ = fast[nut]
        if A_ is None or SCREW.search(L.names[nut]):
            continue
        n0 = float((A_["o"] + A_["a0"] * A_["d"] - o) @ d)
        n1 = float((A_["o"] + A_["a1"] * A_["d"] - o) @ d)
        n0, n1 = min(n0, n1), max(n0, n1)
        s0, s1 = (n1 - 0.2, n1 + gap) if (n0 + n1) / 2 < mid else (n0 - gap, n0 + 0.2)   # slab on the head side
        rc = A_["lat"]
        p0, p1 = o + s0 * d, o + s1 * d
        lo, hi = np.minimum(p0, p1) - rc, np.maximum(p0, p1) + rc
        for i in np.nonzero(np.all((L.lo <= hi) & (L.hi >= lo), axis=1))[0]:
            i = int(i)
            if i in fast or i >= N or i in out:
                continue
            T = cand_cache.get(i)
            if T is None:
                T = cand_cache[i] = L.world_tris(i)
            T = T[np.all((T.max(1) >= lo) & (T.min(1) <= hi), axis=1)]
            if not len(T):
                continue
            q = T - o
            a = q @ d
            T = q[(a.max(1) >= s0) & (a.min(1) <= s1)]
            if not len(T):
                continue
            if _axis_dist_ok(T, e1, e2, rc):
                out.append(i)
    return out


def _axis_dist_ok(T, e1, e2, rc):
    """is any triangle within rc of the axis, seen along the axis?"""
    # distance from the axis to each triangle, seen along the axis (2-D point-to-triangle distance)
    P2 = np.stack([T @ e1, T @ e2], axis=2)                    # (n, 3, 2)
    A, B = P2, np.roll(P2, -1, axis=1)
    E = B - A
    t = np.clip(-(A * E).sum(2) / np.maximum((E * E).sum(2), 1e-12), 0, 1)
    dist = np.linalg.norm(A + t[..., None] * E, axis=2).min(1)
    cr = E[:, :, 0] * (-A[:, :, 1]) - E[:, :, 1] * (-A[:, :, 0])
    inside = np.all(cr >= 0, axis=1) | np.all(cr <= 0, axis=1)
    return bool((inside | (dist <= rc)).any())


SCREW = re.compile(r"screw|SHCS|BHCS|FHCS|HHCS|bolt|螺丝|螺絲|螺栓|螺钉|螺釘|\bM\d+(?:\.\d+)?\s?[xX×]\s?\d+", re.I)
HINGE = re.compile(r"hinge|铰链|鉸鏈|合页|合頁", re.I)
# what a hinge pin turns in: a flanged ball bearing (F695 2RS), a bushing
TURNS_IN = re.compile(r"bearing|bushing|(?<![A-Za-z0-9])F\d{3,4}(?!\d)|(?<![A-Za-z0-9])\d{3,4}\s*-?\s*(?:2RS|RS|ZZ|2Z)|軸承|轴承|軸套|轴套|衬套|襯套", re.I)
PIVOT_HINT = re.compile(r"hinge|door|latch|lever|\blid\b|flap|hatch|gate|swing|pivot|"
                        r"铰|鉸|合页|合頁|门(?!架|型|式)|門(?!架|型|式)|摆臂|擺臂|摇臂|搖臂|翻盖|翻蓋", re.I)


def apply(L, N, node_name, contacts, U, log=print, accept=(), reject=()):
    """Fasteners and what they do.

    Default (what a tightened screw does): it locks the parts it touches.
    A screw stack the user switched on (accept = candidate keys) is treated as a pin instead: a revolute
    constraint with axial retention between the parts it joins.  If a second screw axis or a keyed fit joins
    the same bodies there is no freedom left and the normal zero-dof rule still fuses them, so only real
    single-pin pivots survive.

    Geometry cannot tell a tightened single screw from a screw used as a hinge pin (the CAD is identical), so
    nothing is switched on automatically.  Every stack where exactly one screw axis joins two parts is
    returned as a candidate (those whose parts are named hinge / door / latch / lever first) for the user.
    Returns (contacts, synthetic res entries, pins, fastener set, candidates)."""
    fast = find_fasteners(L, N, node_name)
    if not fast:
        return contacts, {}, [], set(), []
    par = {i: i for i in fast}

    def f(x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x
    touch = collections.defaultdict(list)          # fastener -> [(partner node, points)]
    for a, b, P, Nn, key in contacts:
        fa, fb = a in fast, b in fast
        if fa and fb:
            A, B = fast[a], fast[b]
            if A is None or B is None:
                par[f(a)] = f(b)
            elif abs(A["d"] @ B["d"]) > np.cos(np.radians(2)) and np.linalg.norm(np.cross(B["o"] - A["o"], A["d"])) < 0.6:
                par[f(a)] = f(b)
        elif fa or fb:
            s, o = (a, b) if fa else (b, a)
            touch[s].append((o, P))
    clusters = collections.defaultdict(list)
    for i in fast:
        clusters[f(i)].append(i)
    size = lambda x: float(np.linalg.norm(L.hi[x] - L.lo[x])) if x < N else 0.0
    stacks = []
    for mem in clusters.values():
        axes = [fast[i] for i in mem if fast[i] is not None]
        st = dict(mem=mem, ax=None, order=[], key=None)
        if axes:
            ax = max(axes, key=lambda A: A["a1"] - A["a0"])
            a0 = min(float((A["o"] + A["a0"] * A["d"] - ax["o"]) @ ax["d"]) for A in axes)
            a1 = max(float((A["o"] + A["a1"] * A["d"] - ax["o"]) @ ax["d"]) for A in axes)
            partners = collections.OrderedDict()
            for i in mem:
                for o, P in touch[i]:
                    if _balanced(P, fast[i] or ax):
                        partners[o] = partners.get(o, 0) + len(P)
            st.update(ax=ax, a0=min(a0, ax["a0"]), a1=max(a1, ax["a1"]), order=sorted(partners, key=lambda o: -size(o)))
            st["key"] = "|".join(sorted(L.inst[i][0] for i in mem))        # stable id: instance paths
        stacks.append(st)
    # how many screw axes join each pair of parts
    naxes = collections.Counter()
    for st in stacks:
        for o in st["order"][1:]:
            naxes[frozenset((st["order"][0], o))] += 1
    accept, reject = set(accept), set(reject)
    out = [c for c in contacts if c[0] not in fast and c[1] not in fast]
    lock_of = collections.defaultdict(list)
    nb = collections.defaultdict(set)
    for a, b, P, Nn, key in contacts:
        nb[a].add(b)
        nb[b].add(a)
        if a in fast:
            lock_of[a].append(b)
        if b in fast:
            lock_of[b].append(a)
    syn, pins, cands = {}, [], []
    tri_cache, nclamp = {}, 0
    for st in stacks:
        mem, order = st["mem"], st["order"]
        for i in mem[1:]:
            U("R1 hardware", mem[0], i)
        single = len(order) >= 2 and all(naxes[frozenset((order[0], o))] == 1 for o in order[1:])
        hinted = any(PIVOT_HINT.search(node_name[o]) for o in order[1:]) if len(order) >= 2 else False
        # a hinge says what it is: the only screw joining a part named hinge to the next (an M5 through the
        # hinge arm's flanged bearing into the base) is its pin, so it starts switched on (the user can still
        # switch it off); door / lever / latch names stay
        # only a hint, those are bolted on as often as they swing
        # (a screw holding a hinge leaf on the door or the frame is no pin: the pin goes through a bearing
        # or through both leaves)
        hinge = len(order) >= 2 and any(HINGE.search(node_name[o]) for o in order) and (
            any(TURNS_IN.search(node_name[o]) for o in order) or sum(1 for o in order if HINGE.search(node_name[o])) >= 2)
        pivot = (st["key"] in accept or (single and hinge)) and st["key"] not in reject
        if single:
            cands.append(dict(key=st["key"], o=st["ax"]["o"], d=st["ax"]["d"], parts=list(order), fasteners=list(mem),
                              on=bool(pivot), hinted=bool(hinted)))
        if not pivot:                                  # a tightened screw: lock everything it touches
            for i in mem:
                for o in lock_of[i]:
                    U("R1 fastener", i, o)
            if CLAMP_WITHOUT_CONTACT and len(mem) >= 2 and st["ax"] is not None and any(SCREW.search(node_name[i]) for i in mem):
                seat = set(order)                      # parts the hardware really touches (under the head)
                for o in clamped_parts(L, N, mem, st["ax"], st["a0"], st["a1"], fast, tri_cache):
                    if o not in seat and seat & nb[o]:     # squeezed between the seat part and the nut
                        nclamp += U("R1 clamped", mem[0], o)
            continue
        for i in mem:                                  # other hardware touching a pivot screw rides with it
            for o in lock_of[i]:
                if o in fast:
                    U("R1 hardware", i, o)
        ax = st["ax"]
        U("R1 hardware", mem[0], order[0])
        for o in order[1:]:
            P, Nn = pin_points(ax["o"], ax["d"], st["a0"], st["a1"], max(ax["rmin"], 1.5))
            key = (order[0], o, "pin", len(pins))
            syn[key] = dict(P=P, N=Nn, Pb=np.zeros((0, 3)), Nb=np.zeros((0, 3)), faces_i=[], faces_j=[],
                            fa=None, fb=None, pin=(ax["o"], ax["d"]))
            out.append((order[0], o, P, Nn, key))
            pins.append(dict(o=ax["o"], d=ax["d"], a=order[0], b=o, fasteners=list(mem), key=st["key"]))
    log(f"fasteners {len(fast)} in {len(stacks)} stacks: pivots {len(pins)}, "
        f"single-screw candidates left locked {sum(1 for c in cands if not c['on'])}, clamped without contact {nclamp}")
    return out, syn, pins, set(fast), cands

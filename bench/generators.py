"""Benchmark mechanisms with closed-form ground truth.

Every case returns (StepWriter, truth). Geometry is built in a mechanism frame (plane XY,
joint axes along +z, layers stacked in z), then each part gets its own origin offset and the
whole assembly a random rigid transform G, so the solver never sees a "nice" orientation.

pin_mode: 'integrated' (pin is a solid of the link), 'separate' (pin part with head + clip),
          'missing' (only coaxial holes, like CAD files that omit pins)
names:    'named' (realistic catalogue names) or 'anon' (part1, part2 ...)
"""
import numpy as np
from .stepwriter import StepWriter


def rand_rot(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    a, b, c, d = q
    return np.array([[a*a+b*b-c*c-d*d, 2*(b*c-a*d), 2*(b*d+a*c)],
                     [2*(b*c+a*d), a*a-b*b+c*c-d*d, 2*(c*d-a*b)],
                     [2*(b*d-a*c), 2*(c*d+a*b), a*a-b*b-c*c+d*d]])


def _frame(p0, p1):
    """rigid transform mapping local x-axis onto segment p0->p1 (in plane z)"""
    d = np.asarray(p1, float) - np.asarray(p0, float)
    a = np.arctan2(d[1], d[0])
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = [p0[0], p0[1], 0]
    return T, np.linalg.norm(d[:2])


class Case:
    """one benchmark assembly: parts as lists of solids in their own *link frames*"""

    def __init__(self, rng, names, family):
        self.rng, self.names, self.family = rng, names, family
        self.parts = []            # (key, label, frame 4x4 in mechanism coords, [solids in frame coords])
        self.truth = {"family": family, "joints": [], "names": names}

    def part(self, key, label, frame=None):
        self.parts.append([key, label, np.eye(4) if frame is None else frame, []])
        return self.parts[-1][3]

    def write(self, path):
        G = np.eye(4)
        G[:3, :3] = rand_rot(self.rng)
        G[:3, 3] = self.rng.uniform(-3000, 3000, 3)
        self.truth["G"] = G
        w = StepWriter()
        placed = []
        self.truth["part_names"] = {}
        for n, (key, label, F, solids) in enumerate(self.parts):
            ids = []
            for kind, args in solids:
                if kind == "box":
                    ids.append(w.box(*args))
                elif kind == "bsprism":
                    ids.append(w.bspline_prism(*args))
                else:
                    ids.append(w.tube(*args))
            nm = label if self.names == "named" else f"part{n + 1:02d}"
            self.truth["part_names"][key] = nm
            pd, sr, oax = w.part(nm, ids)
            placed.append((pd, sr, oax, G @ F))
        w.assembly(f"bench_{self.family}", placed)
        w.write(path)
        # joint axes to world
        for j in self.truth["joints"]:
            j["p_w"] = (G[:3, :3] @ np.asarray(j["p"], float) + G[:3, 3]).tolist()
            j["d_w"] = (G[:3, :3] @ np.asarray(j["d"], float)).tolist()
        return self.truth


Z = np.array([0, 0, 1.0])


def pin_joint(case, hole_part, pin_part, p, z_hole, t, rp, c, mode, pin_from_above=True, key=None, hole_frame=None,
              pin_frame=None, label_pin="销轴"):
    """hole boss (tube) in hole_part around p at z_hole..z_hole+t; pin into it from the part above.
    Solids are given in each part's frame (frames passed in)."""
    def to(Fm, q):
        return (np.linalg.inv(Fm) @ np.r_[q, 1])[:3]
    hp = to(hole_frame, [p[0], p[1], z_hole])
    case_hole = [x for x in case.parts if x[0] == hole_part][0][3]
    case_hole.append(("tube", (hp, Z, t, 2.2 * rp, rp + c)))
    if mode == "integrated":
        pp = to(pin_frame, [p[0], p[1], z_hole + c])
        case_pin = [x for x in case.parts if x[0] == pin_part][0][3]
        case_pin.append(("tube", (pp, Z, t + 0.5 * t, rp, 0.0)))      # pin reaching up into the pin part's boss
    elif mode == "separate":
        k = key or f"pin_{hole_part}_{pin_part}"
        pf = np.eye(4)
        pf[:3, 3] = [p[0], p[1], 0.0]
        sol = case.part(k, label_pin, pf)
        sol.append(("tube", ([0, 0, z_hole + c], Z, 2 * t + c, rp, 0.0)))              # shank through both bosses
        sol.append(("tube", ([0, 0, z_hole + 2 * t + 2 * c], Z, 3.0, 1.6 * rp, 0.0)))  # head resting on the upper boss
    # 'missing': nothing
    case.truth["joints"].append({"type": "R", "a": hole_part, "b": pin_part, "p": [p[0], p[1], z_hole], "d": Z.tolist()})


def boss_with_pin(case, part, frame, p, z0, t, rp, mode):
    """the moving part's own boss at p (z0..z0+t) – solid if the pin is integrated, a hole otherwise"""
    q = (np.linalg.inv(frame) @ np.r_[p[0], p[1], z0, 1])[:3]
    sol = [x for x in case.parts if x[0] == part][0][3]
    if mode == "integrated":
        sol.append(("tube", (q, Z, t, 2.2 * rp, 0.0)))
    else:
        sol.append(("tube", (q, Z, t, 2.2 * rp, rp + 0.0)))


def bar(case, part, frame, length, z0, t, w, r_boss):
    sol = [x for x in case.parts if x[0] == part][0][3]
    sol.append(("box", ([0.7 * r_boss, -w, z0], [length - 0.7 * r_boss, w, z0 + t])))


# =====================================================================  families
def four_bar(rng, names="named", mode="integrated", c=0.05):
    a = rng.uniform(30, 45)        # crank
    d = rng.uniform(110, 140)      # ground
    b = rng.uniform(115, 150)      # coupler
    cc = rng.uniform(80, 105)      # rocker
    # Grashof crank-rocker check: s + l <= p + q, crank shortest
    s, l = min(a, b, cc, d), max(a, b, cc, d)
    assert a == s and s + l <= a + b + cc + d - s - l
    t, rp, w = 10.0, 6.0, 7.0
    case = Case(rng, names, "four_bar")
    O2, O4 = np.array([0.0, 0, 0]), np.array([d, 0, 0])
    th2 = np.radians(rng.uniform(40, 80))
    A = O2 + a * np.array([np.cos(th2), np.sin(th2), 0])
    # rocker angle from circle intersection (open configuration)
    th4 = solve_fourbar(a, b, cc, d, th2)
    B = O4 + cc * np.array([np.cos(th4), np.sin(th4), 0])
    case.part("ground", "底座")
    gnd = case.parts[0][3]
    gnd.append(("box", ([-40, -60, -12], [d + 40, 60, 0])))
    Fc, _ = _frame(O2, A)
    case.part("crank", "曲柄", Fc)
    Fk, _ = _frame(A, B)
    case.part("coupler", "连杆", Fk)
    Fr, _ = _frame(O4, B)
    case.part("rocker", "摇杆", Fr)
    z1, z2 = t + c, 2 * (t + c)
    # crank: boss at O2 (pin into ground), boss with hole at A
    bar(case, "crank", Fc, a, z1, t, w, 2.2 * rp)
    boss_with_pin(case, "crank", Fc, O2, z1, t, rp, mode)
    pin_joint(case, "ground", "crank", O2, 0.0, t, rp, c, mode, hole_frame=np.eye(4), pin_frame=Fc)
    bar(case, "rocker", Fr, cc, z1, t, w, 2.2 * rp)
    boss_with_pin(case, "rocker", Fr, O4, z1, t, rp, mode)
    pin_joint(case, "ground", "rocker", O4, 0.0, t, rp, c, mode, hole_frame=np.eye(4), pin_frame=Fr)
    bar(case, "coupler", Fk, b, z2, t, w, 2.2 * rp)
    boss_with_pin(case, "coupler", Fk, A, z2, t, rp, mode)
    pin_joint(case, "crank", "coupler", A, z1, t, rp, c, mode, hole_frame=Fc, pin_frame=Fk)
    boss_with_pin(case, "coupler", Fk, B, z2, t, rp, mode)
    pin_joint(case, "rocker", "coupler", B, z1, t, rp, c, mode, hole_frame=Fr, pin_frame=Fk)
    case.truth.update(dof=1, input=("ground", "crank", O2.tolist()), output=("ground", "rocker", O4.tolist()),
                      params=dict(a=a, b=b, c=cc, d=d, th2=th2, th4=th4), kind="angle")
    return case


def solve_fourbar(a, b, c, d, th2, branch=+1):
    """rocker angle (open branch) for crank angle th2, ground along +x from O2 to O4"""
    A = np.array([a * np.cos(th2), a * np.sin(th2)])
    O4 = np.array([d, 0.0])
    D = np.linalg.norm(A - O4)
    # B is at distance c from O4 and b from A
    ang = np.arctan2(A[1] - O4[1], A[0] - O4[0])
    cosg = (c * c + D * D - b * b) / (2 * c * D)
    g = np.arccos(np.clip(cosg, -1, 1))
    return ang - branch * g


def slider_crank(rng, names="named", mode="integrated", c=0.05):
    r = rng.uniform(30, 45)
    l = rng.uniform(120, 160)
    e = 0.0
    t, rp, w = 10.0, 6.0, 7.0
    case = Case(rng, names, "slider_crank")
    O = np.array([0.0, 0, 0])
    th = np.radians(rng.uniform(30, 70))
    A = O + r * np.array([np.cos(th), np.sin(th), 0])
    x = r * np.cos(th) + np.sqrt(l * l - (r * np.sin(th) - e) ** 2)
    P = np.array([x, e, 0])
    case.part("ground", "底座")
    g = case.parts[0][3]
    g.append(("box", ([-40, -60, -12], [l + r + 120, 60, 0])))
    hw, sh = 18.0, 26.0                                   # slider half width, slider length/2
    g.append(("box", ([r + 20, e + hw + c, 0], [l + r + 110, e + hw + c + 8, t * 0.6])))     # rail walls
    g.append(("box", ([r + 20, e - hw - c - 8, 0], [l + r + 110, e - hw - c, t * 0.6])))
    Fc, _ = _frame(O, A)
    case.part("crank", "曲柄", Fc)
    Fk, _ = _frame(A, P)
    case.part("conrod", "连杆", Fk)
    Fs = np.eye(4)
    Fs[:3, 3] = P
    case.part("slider", "滑块", Fs)
    z1, z2 = t + c, 2 * (t + c)
    bar(case, "crank", Fc, r, z1, t, w, 2.2 * rp)
    boss_with_pin(case, "crank", Fc, O, z1, t, rp, mode)
    pin_joint(case, "ground", "crank", O, 0.0, t, rp, c, mode, hole_frame=np.eye(4), pin_frame=Fc)
    sl = [x for x in case.parts if x[0] == "slider"][0][3]
    sl.append(("box", ([-sh, -hw, c], [sh, hw, z1])))      # sits on the plate, between the walls
    bar(case, "conrod", Fk, l, z2, t, w, 2.2 * rp)
    boss_with_pin(case, "conrod", Fk, A, z2, t, rp, mode)
    pin_joint(case, "crank", "conrod", A, z1, t, rp, c, mode, hole_frame=Fc, pin_frame=Fk)
    boss_with_pin(case, "conrod", Fk, P, z2, t, rp, mode)
    pin_joint(case, "slider", "conrod", P, z1, t, rp, c, mode, hole_frame=Fs, pin_frame=Fk)
    case.truth["joints"].append({"type": "P", "a": "ground", "b": "slider", "p": P.tolist(), "d": [1, 0, 0]})
    case.truth.update(dof=1, input=("ground", "crank", O.tolist()), output=("ground", "slider", [1, 0, 0]),
                      params=dict(r=r, l=l, e=e, th=th, x=x), kind="slide")
    return case


def hinge_stop(rng, names="named", mode="integrated", c=0.05):
    L = rng.uniform(120, 180)
    t, rp, w = 10.0, 7.0, 9.0
    rs = 8.0
    R0 = rng.uniform(0.55, 0.8) * L
    phi_hi = np.radians(rng.uniform(35, 70))
    phi_lo = -np.radians(rng.uniform(35, 70))
    case = Case(rng, names, "hinge_stop")
    case.part("ground", "底座")
    g = case.parts[0][3]
    g.append(("box", ([-L - 30, -L - 30, -12], [L + 30, L + 30, 0])))
    z1 = t + c
    for ph in (phi_hi, phi_lo):
        q = R0 * np.array([np.cos(ph), np.sin(ph), 0])
        g.append(("tube", ([q[0], q[1], 0.0], Z, z1 + t + 5, rs, 0.0)))       # stop posts
    case.part("arm", "摆臂")
    bar(case, "arm", np.eye(4), L, z1, t, w, 2.2 * rp)
    boss_with_pin(case, "arm", np.eye(4), [0, 0, 0], z1, t, rp, mode)
    pin_joint(case, "ground", "arm", [0, 0, 0], 0.0, t, rp, c, mode, hole_frame=np.eye(4), pin_frame=np.eye(4))
    lim_hi = np.degrees(phi_hi - np.arcsin((w + rs) / R0))
    lim_lo = np.degrees(phi_lo + np.arcsin((w + rs) / R0))
    case.truth.update(dof=1, input=("ground", "arm", [0, 0, 0]), kind="limit_angle",
                      limits=(lim_lo, lim_hi), params=dict(L=L, R0=R0))
    return case


def slider_stop(rng, names="named", c=0.05):
    t = 10.0
    gap = rng.uniform(30, 90)
    case = Case(rng, names, "slider_stop")
    case.part("ground", "导轨底座")
    g = case.parts[0][3]
    g.append(("box", ([0, -40, -12], [300, 40, 0])))
    g.append(("box", ([0, 20 + c, 0], [300, 30 + c, 20])))
    g.append(("box", ([0, -30 - c, 0], [300, -20 - c, 20])))
    x1 = 120.0
    g.append(("box", ([x1 + 40 + gap, -10, 0], [x1 + 50 + gap, 10, 15])))     # stop inside the rail
    case.part("block", "滑块")
    b = case.parts[1][3]
    b.append(("box", ([x1, -20, c], [x1 + 40, 20, 18])))
    case.truth["joints"].append({"type": "P", "a": "ground", "b": "block", "p": [x1 + 20, 0, 10], "d": [1, 0, 0]})
    case.truth.update(dof=1, input=("ground", "block", [1, 0, 0]), kind="limit_slide", limits=(None, gap))
    return case


FAMILIES = {"four_bar": four_bar, "slider_crank": slider_crank, "hinge_stop": hinge_stop, "slider_stop": slider_stop}


def cylinder_lever(rng, names="named", mode="integrated", c=0.05):
    """pneumatic cylinder (barrel pinned to ground, rod pinned to a lever pinned to ground)"""
    t, rp, w = 10.0, 6.0, 7.0
    Rq = rng.uniform(90, 130)              # lever: pivot O -> rod pin Q
    th0 = np.radians(rng.uniform(60, 100))
    O = np.array([0.0, 0, 0])
    Q = O + Rq * np.array([np.cos(th0), np.sin(th0), 0])
    P1 = np.array([rng.uniform(260, 320), rng.uniform(-40, 40), 0])
    u = (Q - P1) / np.linalg.norm(Q - P1)
    L0 = np.linalg.norm(Q - P1)
    R_b, r_r = 16.0, 7.0
    case = Case(rng, names, "cylinder_lever")
    case.part("ground", "底座")
    g = case.parts[0][3]
    lo = np.minimum(O, np.minimum(P1, Q)) - 60
    hi = np.maximum(O, np.maximum(P1, Q)) + 60
    g.append(("box", ([lo[0], lo[1], -12], [hi[0], hi[1], 0])))
    z1, z2 = t + c, 2 * (t + c)
    g.append(("tube", ([P1[0], P1[1], 0.0], Z, z1, 2.2 * rp, 0.0)))        # pillar under the barrel lug
    Fl, _ = _frame(O, Q)
    case.part("lever", "摆臂", Fl)
    Fb, _ = _frame(P1, Q)
    case.part("barrel", "SC32X100_c", Fb)
    Fr, _ = _frame(P1, Q)
    case.part("rod", "SC-32x100_r", Fr)
    bar(case, "lever", Fl, Rq, z1, t, w, 2.2 * rp)
    boss_with_pin(case, "lever", Fl, O, z1, t, rp, mode)
    pin_joint(case, "ground", "lever", O, 0.0, t, rp, c, mode, hole_frame=np.eye(4), pin_frame=Fl)
    # barrel: clevis boss at P1 (layer 2) pinned into the ground lug (layer 1), tube along u above it
    boss_with_pin(case, "barrel", Fb, P1, z2, t, rp, mode)
    pin_joint(case, "ground", "barrel", P1, z1, t, rp, c, mode, hole_frame=np.eye(4), pin_frame=Fb)
    zc = z2 + R_b + c
    Lb = 0.55 * L0
    bsol = [x for x in case.parts if x[0] == "barrel"][0][3]
    bsol.append(("tube", ([2.2 * rp + 2, 0, zc], [1, 0, 0], Lb, R_b, r_r + c)))
    bsol.append(("box", ([0, -8, z2 + t - 1], [2.2 * rp + 3, 8, zc])))     # web from clevis to tube
    # rod: sliding in the bore, eye at Q (layer 2) pinned into the lever (layer 1)
    rsol = [x for x in case.parts if x[0] == "rod"][0][3]
    rod0 = 2.2 * rp + 12
    rod1 = L0 - 2.2 * rp - 2
    rsol.append(("tube", ([rod0, 0, zc], [1, 0, 0], rod1 - rod0, r_r, 0.0)))
    rsol.append(("box", ([rod1 - 1, -6, z2 + t - 1], [L0 + 2, 6, zc + 3])))    # block down to the eye
    boss_with_pin(case, "rod", Fr, Q, z2, t, rp, mode)
    pin_joint(case, "lever", "rod", Q, z1, t, rp, c, mode, hole_frame=Fl, pin_frame=Fr)
    case.truth["joints"].append({"type": "P", "a": "barrel", "b": "rod", "p": ((P1 + Q) / 2).tolist(), "d": u.tolist()})
    D = np.linalg.norm(P1 - O)
    case.truth.update(dof=1, input=("barrel", "rod", u.tolist()), output=("ground", "lever", O.tolist()), kind="stroke",
                      params=dict(Rq=Rq, D=D, L0=L0, th0=th0, phiP=np.arctan2(P1[1] - O[1], P1[0] - O[0])))
    return case


def lever_angle(prm, L):
    """lever angle for cylinder length L (same branch as th0)"""
    Rq, D, phiP, th0 = prm["Rq"], prm["D"], prm["phiP"], prm["th0"]
    g = np.arccos(np.clip((Rq * Rq + D * D - L * L) / (2 * Rq * D), -1, 1))
    sgn = np.sign(np.sin(th0 - phiP)) or 1.0
    return phiP + sgn * g


FAMILIES["cylinder_lever"] = cylinder_lever


LEAD_NAMES = [("T8x8 lead screw", 8.0), ("T8x2 lead screw", 2.0), ("Tr12x3 leadscrew", 3.0), ("SFU1605 ball screw", 5.0)]


def lead_screw(rng, names="named", mode="integrated", c=0.05):
    """lead screw table (a printer's Z, a linear stage): the screw turns in two end bosses of the frame, the
    carriage rides on two guide rods clamped at both ends and carries the nut.  Truth: travel = lead x turns.
    `mode` decides how the rods sit in the frame: 'integrated' (rods are part of the frame), 'separate' (own
    parts pressed into the end bosses)."""
    Lx = rng.uniform(180, 260)          # inner length between the end bosses
    te = 12.0                           # end boss length
    H = rng.uniform(35, 50)             # axis height above the plate
    rd = rng.uniform(30, 45)            # rod offset from the screw
    rs, rr = 4.0, 4.0                   # screw / rod radius
    Lc = rng.uniform(30, 45)            # carriage length
    nm, lead = LEAD_NAMES[int(rng.integers(len(LEAD_NAMES)))]
    xc = rng.uniform(0.3, 0.6) * Lx     # carriage start (from the inner face of the near boss)
    case = Case(rng, names, "lead_screw")
    case.part("ground", "底座")
    g = case.parts[0][3]
    g.append(("box", ([-te - 20, -rd - 30, -12], [Lx + te + 20, rd + 30, 0])))
    X = np.array([1.0, 0, 0])
    for x0 in (-te, Lx):                                   # the two end bosses (x0 .. x0 + te)
        for y, r_in in ((0.0, rs + c), (rd, rr), (-rd, rr)):
            ro = 2.2 * max(rs, rr)
            g.append(("tube", ([x0, y, H], X, te, ro, r_in if (y == 0 or mode == "separate") else 0.0)))
            g.append(("box", ([x0, y - ro, 0], [x0 + te, y + ro, H - 0.8 * ro])))       # pedestal
    for k, y in enumerate((rd, -rd)):
        if mode == "separate":
            f = np.eye(4)
            f[:3, 3] = [0, y, H]
            case.part(f"rod{k}", "guide rod 8mm", f).append(("tube", ([-te, 0, 0], X, Lx + 2 * te, rr, 0.0)))
        else:                                              # rods drawn as solids of the frame, between the bosses
            g.append(("tube", ([0, y, H], X, Lx, rr, 0.0)))
    fs = np.eye(4)
    fs[:3, 3] = [0, 0, H]
    case.part("screw", nm, fs).append(("tube", ([-te - 8, 0, 0], X, Lx + 2 * te + 16, rs, 0.0)))
    fc = np.eye(4)
    fc[:3, 3] = [xc, 0, H]
    cs = case.part("carriage", "滑台 carriage", fc)
    ro = 2.2 * max(rs, rr)
    for y, r_in in ((0.0, rs + c), (rd, rr + c), (-rd, rr + c)):
        cs.append(("tube", ([0, y, 0], X, Lc, ro, r_in)))
    cs.append(("box", ([0, -rd - ro, ro * 0.8], [Lc, rd + ro, ro * 0.8 + 10])))         # table on top
    p_s = [0.0, 0.0, H]
    case.truth["joints"] += [
        {"type": "R", "a": "ground", "b": "screw", "p": p_s, "d": X.tolist()},
        {"type": "P", "a": "ground", "b": "carriage", "p": [xc, 0, H], "d": X.tolist()},
        {"type": "H", "a": "screw", "b": "carriage", "p": p_s, "d": X.tolist()},
    ]
    case.truth.update(dof=1, input=("ground", "screw", p_s), output=("ground", "carriage", X.tolist()), kind="screw",
                      params=dict(lead=lead, xc=xc, Lx=Lx, Lc=Lc), limits=(-xc, Lx - Lc - xc))
    return case


FAMILIES["lead_screw"] = lead_screw


def cam_follower(rng, names="named", mode="integrated", c=0.05):
    """eccentric disk cam on a pin in the frame, flat-faced follower sliding in guide walls above it
    (spring-loaded onto the cam: kept in contact).  Truth: follower lift = e (sin(th0 + th) - sin th0)."""
    t, rp = 10.0, 6.0
    e = rng.uniform(8, 18)                     # eccentricity
    Rc = rng.uniform(32, 42)                   # disk radius (> e + boss)
    th0 = rng.uniform(0, 2 * np.pi)            # where the disk centre points at the start
    w = e + 12                                 # follower half width (covers the contact point's x = +-e)
    Lf = 60.0
    case = Case(rng, names, "cam_follower")
    O = np.array([0.0, 0, 0])
    C0 = O + e * np.array([np.cos(th0), np.sin(th0), 0])
    yf = C0[1] + Rc + c                        # follower's flat bottom face, resting on the disk
    case.part("ground", "底座")
    g = case.parts[0][3]
    g.append(("box", ([-Rc - e - 40, -Rc - e - 30, -12], [Rc + e + 40, e + Rc + Lf + 2 * e + 40, 0])))
    z1 = t + c                                 # cam hub layer (on the pin)
    zd = z1 + t + 5                            # disk layer, above the hub (and above a separate pin's head)
    y_w = e + Rc + 6                           # guide walls start above anything the cam reaches
    for sx in (+1, -1):
        x_in = sx * (w + c)
        g.append(("box", ([min(x_in, x_in + 8 * sx), y_w, 0], [max(x_in, x_in + 8 * sx), y_w + Lf + 2 * e + 20, zd + t])))
    case.part("cam", "偏心輪 cam")
    cs = case.parts[-1][3]
    boss_with_pin(case, "cam", np.eye(4), O, z1, t, rp, mode)
    cs.append(("tube", ([C0[0], C0[1], zd], Z, t, Rc, 0.0)))     # the eccentric disk
    pin_joint(case, "ground", "cam", O, 0.0, t, rp, c, mode, hole_frame=np.eye(4), pin_frame=np.eye(4))
    Ff = np.eye(4)
    Ff[:3, 3] = [0, yf, 0]
    case.part("follower", "從動件 follower", Ff)
    fs = case.parts[-1][3]
    fs.append(("box", ([-w, 0, zd], [w, Lf, zd + t])))          # flat face at local y = 0 on the disk's layer
    fs.append(("box", ([-w, Lf - 25, c], [w, Lf, zd])))         # foot down onto the plate, between the walls
    case.truth["joints"] += [
        {"type": "P", "a": "ground", "b": "follower", "p": [0, yf + Lf / 2, zd], "d": [0, 1.0, 0]},
        {"type": "K", "a": "cam", "b": "follower", "p": [C0[0], C0[1] + Rc, zd + t / 2], "d": [0, 1.0, 0]},
    ]
    case.truth.update(dof=1, input=("ground", "cam", O.tolist()), output=("ground", "follower", [0, 1.0, 0]),
                      kind="cam", params=dict(e=e, Rc=Rc, th0=th0))
    return case


FAMILIES["cam_follower"] = cam_follower


def cam_roller(rng, names="named", mode="integrated", c=0.05):
    """eccentric disk cam with a roller follower: the roller turns on a pin of the follower, which slides in
    guide walls along a line through the cam pivot.  Truth: roller centre at
    y = e sin(phi) + sqrt((Rc + r)^2 - e^2 cos^2(phi)), phi = th0 + th.  The roller's own spin changes nothing:
    like any idle spinner it is held to its pin (R9), so the mechanism has one degree of freedom."""
    t, rp, rpr = 10.0, 6.0, 4.0
    e = rng.uniform(8, 18)
    Rc = rng.uniform(32, 42)
    th0 = rng.uniform(0, 2 * np.pi)
    rr = 2.2 * rpr                             # roller radius (the roller is the boss around its pin)
    rf = rr + c                                # drawn with the clearance kept as a gap
    yr0 = e * np.sin(th0) + np.sqrt((Rc + rf) ** 2 - (e * np.cos(th0)) ** 2)
    wf, Lf = 14.0, 70.0
    case = Case(rng, names, "cam_roller")
    O = np.array([0.0, 0, 0])
    C0 = O + e * np.array([np.cos(th0), np.sin(th0), 0])
    case.part("ground", "底座")
    g = case.parts[0][3]
    z1 = t + c
    zd = z1 + t + 5                            # disk and roller layer
    zf = zd + t + c                            # follower layer, above the roller
    g.append(("box", ([-Rc - e - 40, -Rc - e - 30, -12], [Rc + e + 40, e + Rc + 2 * rr + Lf + 2 * e + 40, 0])))
    y_w = e + Rc + 2 * rr + 6                  # guide walls start above anything cam and roller reach
    for sx in (+1, -1):
        x_in = sx * (wf + c)
        g.append(("box", ([min(x_in, x_in + 8 * sx), y_w, 0], [max(x_in, x_in + 8 * sx), y_w + Lf + 2 * e + 20, zf + t])))
    case.part("cam", "偏心輪 cam")
    cs = case.parts[-1][3]
    boss_with_pin(case, "cam", np.eye(4), O, z1, t, rp, mode)
    cs.append(("tube", ([C0[0], C0[1], zd], Z, t, Rc, 0.0)))
    pin_joint(case, "ground", "cam", O, 0.0, t, rp, c, mode, hole_frame=np.eye(4), pin_frame=np.eye(4))
    Pr = np.array([0.0, yr0, 0])
    Fr = np.eye(4)
    Fr[:3, 3] = Pr
    case.part("roller", "滾子 roller", Fr)
    Ff = np.eye(4)
    Ff[:3, 3] = Pr
    case.part("follower", "從動件 follower", Ff)
    pin_joint(case, "roller", "follower", Pr, zd, t, rpr, c, "integrated", hole_frame=Fr, pin_frame=Ff)
    case.truth["joints"].pop()                 # (its pin joint is not asked for: see above)
    boss_with_pin(case, "follower", Ff, Pr, zf, t, rpr, "integrated")
    fs = case.parts[-1][3]
    fs.append(("box", ([-wf, 0.7 * rr, zf], [wf, Lf, zf + t])))            # stem up between the walls
    fs.append(("box", ([-wf, Lf - 25, c], [wf, Lf, zf])))                   # foot down onto the plate
    case.truth["joints"] += [
        {"type": "P", "a": "ground", "b": "follower", "p": [0, yr0 + Lf / 2, zf], "d": [0, 1.0, 0]},
        {"type": "K", "a": "cam", "b": "roller", "p": [0, yr0 - rf, zd + t / 2], "d": [0, 1.0, 0]},
    ]
    case.truth.update(dof=1, input=("ground", "cam", O.tolist()), output=("ground", "follower", [0, 1.0, 0]),
                      kind="cam", params=dict(e=e, Rc=Rc, th0=th0, rf=rf))
    return case


FAMILIES["cam_roller"] = cam_roller


def _cam_profile(rng, need_r=0.0):
    """a smooth convex cam outline: periodic cubic B-spline through-ish r(phi) = R0 + a cos + b cos 2;
    returns (control points m x 2, dense points of the exact curve n x 2).  need_r: the smallest radius of
    curvature allowed (a roller must fit in every hollow)"""
    from scipy.interpolate import BSpline
    for _ in range(200):
        R0, a, b = rng.uniform(34, 40), rng.uniform(5, 10), rng.uniform(1.5, 3.5)
        pa, pb = rng.uniform(0, 2 * np.pi, 2)
        ph = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        r = R0 + a * np.cos(ph - pa) + b * np.cos(2 * (ph - pb))
        C = np.c_[r * np.cos(ph), r * np.sin(ph)]
        Pw = np.vstack([C, C[:3]])
        crv = BSpline(np.arange(len(Pw) + 4, dtype=float), Pw, 3)
        u = np.linspace(3, len(C) + 3, 20000, endpoint=False)
        D, D1, D2 = crv(u), crv.derivative(1)(u), crv.derivative(2)(u)
        k = (D1[:, 0] * D2[:, 1] - D1[:, 1] * D2[:, 0]) / np.linalg.norm(D1, axis=1) ** 3     # curvature (ccw > 0)
        if k.min() > 0 and 1 / k.max() > need_r:
            return C, D
    raise RuntimeError("no cam profile")


def _rot(D, th):
    c_, s_ = np.cos(th), np.sin(th)
    return np.c_[c_ * D[:, 0] - s_ * D[:, 1], s_ * D[:, 0] + c_ * D[:, 1]]


def cam_profile(rng, names="named", mode="integrated", c=0.05, follower="flat"):
    """disk cam of free outline (a B-spline side face, as CAD writes one) on a pin in the frame; flat-faced or
    roller follower sliding along a line through the pivot.  Truth from the exact B-spline:
    flat: face height = max y of the turned outline; roller: centre = max (y + sqrt(r^2 - x^2))."""
    t, rp, rpr = 10.0, 6.0, 4.0
    rr = 2.2 * rpr
    rf = rr + c
    C, D = _cam_profile(rng, need_r=rr + 2 if follower == "roller" else 0.0)
    Rmax = float(np.linalg.norm(D, axis=1).max())

    def height(th):
        X = _rot(D, th)
        if follower == "flat":
            return float(X[:, 1].max())
        m_ = np.abs(X[:, 0]) < rf
        return float((X[m_, 1] + np.sqrt(rf ** 2 - X[m_, 0] ** 2)).max())
    h0 = height(0.0)
    case = Case(rng, names, "cam_profile" if follower == "flat" else "cam_profile_roller")
    O = np.array([0.0, 0, 0])
    z1 = t + c
    zd = z1 + t + 5
    zf = zd + t + c if follower == "roller" else zd
    w = Rmax + 5 if follower == "flat" else 14.0
    Lf = 70.0
    reach = Rmax + (2 * rr if follower == "roller" else 0) + 6
    case.part("ground", "底座")
    g = case.parts[0][3]
    g.append(("box", ([-Rmax - 50, -Rmax - 30, -12], [Rmax + 50, reach + Lf + 2 * Rmax, 0])))
    for sx in (+1, -1):
        x_in = sx * (w + c)
        g.append(("box", ([min(x_in, x_in + 8 * sx), reach, 0], [max(x_in, x_in + 8 * sx), reach + Lf + Rmax, zf + t])))
    case.part("cam", "凸輪 cam")
    cs = case.parts[-1][3]
    boss_with_pin(case, "cam", np.eye(4), O, z1, t, rp, mode)
    cs.append(("bsprism", (C, zd, zd + t)))
    pin_joint(case, "ground", "cam", O, 0.0, t, rp, c, mode, hole_frame=np.eye(4), pin_frame=np.eye(4))
    if follower == "flat":
        yf = h0 + c
        Ff = np.eye(4)
        Ff[:3, 3] = [0, yf, 0]
        case.part("follower", "從動件 follower", Ff)
        fs = case.parts[-1][3]
        fs.append(("box", ([-w, 0, zd], [w, Lf, zd + t])))
        fs.append(("box", ([-w, Lf - 25, c], [w, Lf, zd])))
        kb = "follower"
    else:
        Pr = np.array([0.0, h0, 0])
        Fr = np.eye(4)
        Fr[:3, 3] = Pr
        case.part("roller", "滾子 roller", Fr)
        Ff = np.eye(4)
        Ff[:3, 3] = Pr
        case.part("follower", "從動件 follower", Ff)
        pin_joint(case, "roller", "follower", Pr, zd, t, rpr, c, "integrated", hole_frame=Fr, pin_frame=Ff)
        case.truth["joints"].pop()             # the idle roller is held to its pin (R9): not asked for
        boss_with_pin(case, "follower", Ff, Pr, zf, t, rpr, "integrated")
        fs = case.parts[-1][3]
        fs.append(("box", ([-w, 0.7 * rr, zf], [w, Lf, zf + t])))
        fs.append(("box", ([-w, Lf - 25, c], [w, Lf, zf])))
        kb = "roller"
    case.truth["joints"] += [
        {"type": "P", "a": "ground", "b": "follower", "p": [0, h0 + Lf / 2, zf], "d": [0, 1.0, 0]},
        {"type": "K", "a": "cam", "b": kb, "p": [0, h0, zd + t / 2], "d": [0, 1.0, 0]},
    ]
    case.truth.update(dof=1, input=("ground", "cam", O.tolist()), output=("ground", "follower", [0, 1.0, 0]),
                      kind="cam", params=dict(lift=lambda th: height(th) - h0))
    return case


FAMILIES["cam_profile"] = cam_profile
FAMILIES["cam_profile_roller"] = lambda rng, **k: cam_profile(rng, follower="roller", **k)


# ---------------------------------------------------------------- pneumatic cylinders
ROD_R = {20: 5.0, 25: 5.0, 32: 6.0, 40: 8.0, 50: 10.0, 63: 10.0}


def _cyl_name(rng, kind, D, S):
    """a catalogue-style model number (AirTAC or CKD) for a cylinder of bore D and stroke S"""
    S = int(S)
    if kind == "rod":
        opts = [f"SC{D}X{S}S", f"MAL{D}X{S}", f"SI{D}X{S}S", f"SCA2-00-{D}B-{S}", f"CMK2-00-{D}-{S}", f"SSD-L-{D}-{S}"]
    elif kind == "guided":
        opts = [f"TN{D}X{S}S", f"TCL{D}X{S}S", f"STG-M-{D}-{S}", f"STS-B-{D}-{S}"]
    else:
        opts = [f"HLQ{D}X{S}SA", f"HLH{D}X{S}S", f"LCR-{D}-{S}", f"LCG-{D}-{S}"]
    return str(rng.choice(opts))


def _pocket(g, x0, x1, hw, h=5.0, c=0.0):
    """walls on the ground plate round a foot x0..x1, -hw..hw: the body sits in it, held every way"""
    g.append(("box", ([x0 - 8, hw + c, 0], [x1 + 8, hw + c + 8, h])))
    g.append(("box", ([x0 - 8, -hw - c - 8, 0], [x1 + 8, -hw - c, h])))
    g.append(("box", ([x0 - 8 - c, -hw, 0], [x0 - c, hw, h])))
    g.append(("box", ([x1 + c, -hw, 0], [x1 + 8 + c, hw, h])))


def _barrel(sol, y, zc, x0, Lb, Rb, Ro, rr, tc, c, front=True):
    """a cylinder barrel along +x at (y, zc): rear cover x0-tc..x0, tube x0..x0+Lb, front cover with the rod hole"""
    sol.append(("tube", ([x0 - tc, y, zc], [1, 0, 0], tc, Ro, 0.0)))
    sol.append(("tube", ([x0, y, zc], [1, 0, 0], Lb, Ro, Rb)))
    if front:
        sol.append(("tube", ([x0 + Lb, y, zc], [1, 0, 0], tc, Ro, rr + c)))


def _rod(sol, y, zc, xin, Lp, Rp, rr, tip):
    """piston xin..xin+Lp (none if Lp == 0) and rod on to the tip"""
    if Lp > 0:
        sol.append(("tube", ([xin, y, zc], [1, 0, 0], Lp, Rp, 0.0)))
    sol.append(("tube", ([xin + Lp, y, zc], [1, 0, 0], tip - xin - Lp, rr, 0.0)))


def cylinder(rng, names="named", mode="rod", c=0.05):
    """an air cylinder on a ground plate: 'rod' (piston rod, rod end guided in a slot), 'rod_plain' (the same
    drawn without a piston: the rod in a blind bore, as simplified CAD draws one), 'guided' (twin rods with
    an end plate, AirTAC TN / CKD STG), 'slide' (slide table on the body, AirTAC HLQ / CKD LCR).  Drawn
    somewhere along its stroke.  Truth: the travel window (-s0, S - s0) of the moving part along +x, the
    stroke source the app must name, and whether it must be seen as driven."""
    D = int(rng.choice([20, 25, 32, 40, 50, 63]))
    S = float(rng.choice([25, 50, 75, 100, 125]))
    s0 = float(rng.uniform(0.15, 0.85) * S)
    Rb, rr = D / 2.0, ROD_R[D]
    Ro, tc = Rb + 4.0, 10.0
    case = Case(rng, names, "cylinder")
    kind = {"rod": "rod", "rod_plain": "rod", "guided": "guided", "slide": "slide"}[mode]
    model = _cyl_name(rng, kind, D, S)
    case.part("ground", "底板")
    g = case.parts[0][3]
    case.part("body", model)
    b = case.parts[1][3]
    mov_label = {"rod": model + "_rod", "rod_plain": "活塞杆", "guided": "推板", "slide": "滑台"}[mode]
    case.part("rod", mov_label)
    r = case.parts[2][3]
    if mode in ("rod", "rod_plain", "guided"):
        piston = mode != "rod_plain"
        Lp = 0.5 * D if piston else 0.0
        if piston:
            Lb = S + Lp                                     # bore: the piston runs S between the covers
        else:
            Lb = S + 4.0 * rr                               # blind bore; the rod keeps 2 diameters in it
            Rb_ = rr + c
        ys = [0.0] if mode != "guided" else [-(Ro + 3.0), Ro + 3.0]
        zc = Ro + 6.0
        hw = (abs(ys[0]) + Ro) if mode == "guided" else Ro * 0.7
        for y in ys:
            if piston:
                _barrel(b, y, zc, 0.0, Lb, Rb, Ro, rr, tc, c)
            else:
                _barrel(b, y, zc, 0.0, Lb, Rb_, Ro, rr, tc, c, front=False)
        x1b = Lb + (tc if piston else 0.0)
        b.append(("box", ([-tc, -hw, c], [x1b, hw, zc - Ro + 1.0])))          # foot, sits in the pocket
        if mode == "guided":
            b.append(("box", ([-tc, -(abs(ys[0]) - Ro + 0.5), zc - 2], [x1b, abs(ys[0]) - Ro + 0.5, zc + 2])))   # web
        _pocket(g, -tc, x1b, hw, c=c)
        g.append(("box", ([-tc - 40, -80, -12], [x1b + S + 120, 80, 0])))   # plate
        tip0 = x1b + 15.0                                   # rod tip when fully back
        for y in ys:
            _rod(r, y, zc, s0, Lp, Rb - c, rr, tip0 + s0)
        if mode == "guided":
            r.append(("box", ([tip0 + s0, -(abs(ys[0]) + Ro), zc - Ro], [tip0 + s0 + 12, abs(ys[0]) + Ro, zc + Ro])))
        else:
            # rod end block in a slot of the plate: it keeps the rod from turning
            r.append(("box", ([tip0 + s0, -15, c], [tip0 + s0 + 20, 15, zc + 15])))
            g.append(("box", ([x1b + 8, 15 + c, 0], [x1b + S + 100, 15 + c + 8, 20])))
            g.append(("box", ([x1b + 8, -15 - c - 8, 0], [x1b + S + 100, -15 - c, 20])))
        P = [x1b / 2, 0, zc]
    else:
        B, W, H = S + 2.0 * D + 40.0, 2.0 * D + 10.0, D + 20.0
        T = B + S
        b.append(("box", ([0, -W / 2, c], [B, W / 2, H])))
        _pocket(g, 0.0, B, W / 2, c=c)
        g.append(("box", ([-S - 40, -W, -12], [B + S + 40, W, 0])))
        a = -S + s0
        r.append(("box", ([a, -W / 2, H + c], [a + T, W / 2, H + c + 8])))                 # table
        for sy in (1, -1):                                                                  # skirts on the sides
            y0, y1 = (W / 2 + c, W / 2 + c + 4) if sy > 0 else (-W / 2 - c - 4, -W / 2 - c)
            r.append(("box", ([a, y0, H - 10], [a + T, y1, H + c + 8])))
        r.append(("box", ([a + T, -W / 2, H - 15], [a + T + 8, W / 2, H + c + 8])))         # front end plate
        r.append(("box", ([a - 8, -W / 2, H - 15], [a, W / 2, H + c])))                     # rear stopper
        P = [B / 2, 0, H]
    case.truth["joints"].append({"type": "P", "a": "body", "b": "rod", "p": P, "d": [1, 0, 0]})
    need_power = names == "named" or mode != "slide"
    src = "型號行程" if names == "named" else ("幾何估計" if mode == "rod_plain" else None)
    case.truth.update(dof=1, input=("body", "rod", [1, 0, 0]), kind="cylinder", limits=(-s0, S - s0),
                      params=dict(D=D, S=S, s0=s0, model=model, power=need_power, src=src))
    return case


FAMILIES["cylinder"] = cylinder

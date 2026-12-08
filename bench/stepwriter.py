"""Minimal STEP (ISO 10303-21) writer for benchmark assemblies.

Primitives (exact B-rep, like a CAD export): box, cylinder, tube (cylinder with a hole).
A part may hold several solids (multi-body part).  The assembly places every part with a
rigid transform (AXIS2_PLACEMENT_3D pair, SolidWorks-like CDSR structure).
"""
import numpy as np


def step_str(s):
    """STEP string body: non-ASCII as \\X2\\ UTF-16 hex runs (as CAD exports write it), so the file is plain
    ASCII and does not depend on the locale it was written in"""
    out, run = [], []
    for ch in s.replace("'", "''") + "\0":
        if ord(ch) > 127:
            run.append(ch.encode("utf-16-be").hex().upper())
            continue
        if run:
            out.append("\\X2\\" + "".join(run) + "\\X0\\")
            run = []
        if ch != "\0":
            out.append(ch)
    return "".join(out)


class StepWriter:
    def __init__(self):
        self.lines = []
        self.n = 0
        self.add("APPLICATION_CONTEXT ( 'bench' )")        # #1, used as a generic context reference

    def add(self, text):
        self.n += 1
        self.lines.append(f"#{self.n} = {text} ;")
        return self.n

    # -------- basic geometry
    def pt(self, p):
        return self.add("CARTESIAN_POINT ( 'NONE', ( %.10f, %.10f, %.10f ) )" % tuple(p))

    def dr(self, d):
        d = np.asarray(d, float) / np.linalg.norm(d)
        return self.add("DIRECTION ( 'NONE', ( %.12f, %.12f, %.12f ) )" % tuple(d))

    def ax(self, o, z, x):
        return self.add(f"AXIS2_PLACEMENT_3D ( 'NONE', #{self.pt(o)}, #{self.dr(z)}, #{self.dr(x)} )")

    def vtx(self, p):
        return self.add(f"VERTEX_POINT ( 'NONE', #{self.pt(p)} )")

    def line_edge(self, v1, v2, p1, p2):
        d = np.asarray(p2, float) - np.asarray(p1, float)
        vec = self.add(f"VECTOR ( 'NONE', #{self.dr(d)}, {np.linalg.norm(d):.10f} )")
        ln = self.add(f"LINE ( 'NONE', #{self.pt(p1)}, #{vec} )")
        return self.add(f"EDGE_CURVE ( 'NONE', #{v1}, #{v2}, #{ln}, .T. )")

    def circle_edge(self, o, z, x, r):
        circ = self.add(f"CIRCLE ( 'NONE', #{self.ax(o, z, x)}, {r:.10f} )")
        p = np.asarray(o, float) + r * np.asarray(x, float) / np.linalg.norm(x)
        v = self.vtx(p)
        return self.add(f"EDGE_CURVE ( 'NONE', #{v}, #{v}, #{circ}, .T. )")

    def loop(self, oriented):
        oes = [self.add(f"ORIENTED_EDGE ( 'NONE', *, *, #{e}, {'.T.' if s else '.F.'} )") for e, s in oriented]
        return self.add("EDGE_LOOP ( 'NONE', ( %s ) )" % ", ".join(f"#{o}" for o in oes))

    def face(self, loops, surf, sense=True):
        b = []
        for k, lp in enumerate(loops):
            kind = "FACE_OUTER_BOUND" if k == 0 else "FACE_BOUND"
            b.append(self.add(f"{kind} ( 'NONE', #{lp}, .T. )"))
        return self.add("ADVANCED_FACE ( 'NONE', ( %s ), #%d, %s )" % (", ".join(f"#{x}" for x in b), surf,
                                                                        ".T." if sense else ".F."))

    def solid(self, faces):
        sh = self.add("CLOSED_SHELL ( 'NONE', ( %s ) )" % ", ".join(f"#{f}" for f in faces))
        return self.add(f"MANIFOLD_SOLID_BREP ( 'NONE', #{sh} )")

    # -------- primitives (in part coordinates)
    def box(self, lo, hi):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        P = {(i, j, k): np.array([(lo, hi)[i][0], (lo, hi)[j][1], (lo, hi)[k][2]]) for i in (0, 1) for j in (0, 1) for k in (0, 1)}
        V = {key: self.vtx(p) for key, p in P.items()}
        E = {}

        def edge(a, b):
            if (a, b) in E:
                return E[(a, b)], True
            if (b, a) in E:
                return E[(b, a)], False
            E[(a, b)] = self.line_edge(V[a], V[b], P[a], P[b])
            return E[(a, b)], True
        faces = []
        for axis in range(3):
            for side in (0, 1):
                others = [a for a in range(3) if a != axis]
                cyc = []
                for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    key = [0, 0, 0]
                    key[axis], key[others[0]], key[others[1]] = side, u, v
                    cyc.append(tuple(key))
                lp = self.loop([edge(cyc[k], cyc[(k + 1) % 4]) for k in range(4)])
                n = np.zeros(3)
                n[axis] = 1 if side else -1
                c = (P[cyc[0]] + P[cyc[2]]) / 2
                xdir = np.zeros(3)
                xdir[others[0]] = 1
                pl = self.add(f"PLANE ( 'NONE', #{self.ax(c, n, xdir)} )")
                faces.append(self.face([lp], pl, True))
        return self.solid(faces)

    def tube(self, base, axis, length, r_out, r_in=0.0):
        """cylinder (r_in=0) or tube from `base` along `axis`"""
        z = np.asarray(axis, float) / np.linalg.norm(axis)
        x = np.cross(z, [1.0, 0, 0] if abs(z[0]) < 0.9 else [0, 1.0, 0])
        x /= np.linalg.norm(x)
        b0 = np.asarray(base, float)
        b1 = b0 + z * length
        co0 = self.circle_edge(b0, z, x, r_out)
        co1 = self.circle_edge(b1, z, x, r_out)
        faces = []
        cyl = self.add(f"CYLINDRICAL_SURFACE ( 'NONE', #{self.ax(b0, z, x)}, {r_out:.10f} )")
        faces.append(self.face([self.loop([(co1, True)]), self.loop([(co0, False)])], cyl, True))
        p0 = self.add(f"PLANE ( 'NONE', #{self.ax(b0, -z, x)} )")
        p1 = self.add(f"PLANE ( 'NONE', #{self.ax(b1, z, x)} )")
        if r_in > 0:
            ci0 = self.circle_edge(b0, z, x, r_in)
            ci1 = self.circle_edge(b1, z, x, r_in)
            cyi = self.add(f"CYLINDRICAL_SURFACE ( 'NONE', #{self.ax(b0, z, x)}, {r_in:.10f} )")
            faces.append(self.face([self.loop([(ci0, True)]), self.loop([(ci1, False)])], cyi, False))
            faces.append(self.face([self.loop([(co0, True)]), self.loop([(ci0, False)])], p0, True))
            faces.append(self.face([self.loop([(co1, True)]), self.loop([(ci1, False)])], p1, True))
        else:
            faces.append(self.face([self.loop([(co0, True)])], p0, True))
            faces.append(self.face([self.loop([(co1, True)])], p1, True))
        return self.solid(faces)

    def bspline_prism(self, ctrl, z0, z1, degree=3):
        """closed periodic B-spline profile (control points ctrl, m x 2 in the part's xy plane, not repeated)
        extruded from z0 to z1 along +z: a B-spline side face and two flat caps, as CAD writes a cam"""
        from scipy.interpolate import BSpline
        P = np.asarray(ctrl, float)
        m, p = len(P), degree
        Pw = np.vstack([P, P[:p]])                       # wrapped: periodic, C2 all round
        kn = np.arange(m + p + p + 1, dtype=float)       # uniform knots, domain [p, m + p]
        crv = BSpline(kn, Pw, p)
        s0 = crv(float(p))
        mults = "(" + ", ".join("1" for _ in kn) + ")"
        knots = "(" + ", ".join(f"{k:.1f}" for k in kn) + ")"

        def curve(z):
            pts = ", ".join(f"#{self.pt([q[0], q[1], z])}" for q in Pw)
            c = self.add(f"B_SPLINE_CURVE_WITH_KNOTS ( 'NONE', {p}, ( {pts} ), .UNSPECIFIED., .T., .F., {mults}, {knots}, .UNSPECIFIED. )")
            v = self.vtx([s0[0], s0[1], z])
            return self.add(f"EDGE_CURVE ( 'NONE', #{v}, #{v}, #{c}, .T. )")
        e0, e1 = curve(z0), curve(z1)
        rows = ", ".join("( " + f"#{self.pt([q[0], q[1], z0])}, #{self.pt([q[0], q[1], z1])}" + " )" for q in Pw)
        surf = self.add(f"B_SPLINE_SURFACE_WITH_KNOTS ( 'NONE', {p}, 1, ( {rows} ), .UNSPECIFIED., .T., .F., .F., "
                        f"{mults}, ( 2, 2 ), {knots}, ( 0.0, 1.0 ), .UNSPECIFIED. )")
        # the side's orientation: (dP/du x dP/dv) points out of a counter-clockwise profile
        side = self.face([self.loop([(e1, True)]), self.loop([(e0, False)])], surf, True)
        x = [1.0, 0, 0]
        p0 = self.add(f"PLANE ( 'NONE', #{self.ax([0, 0, z0], [0, 0, -1.0], x)} )")
        p1 = self.add(f"PLANE ( 'NONE', #{self.ax([0, 0, z1], [0, 0, 1.0], x)} )")
        bot = self.face([self.loop([(e0, False)])], p0, True)
        top = self.face([self.loop([(e1, True)])], p1, True)
        return self.solid([side, bot, top])

    # -------- product structure
    def part(self, name, solids):
        name = step_str(name)
        prod = self.add(f"PRODUCT ( '{name}', '{name}', '', ( #1 ) )")
        pdf = self.add(f"PRODUCT_DEFINITION_FORMATION ( '', '', #{prod} )")
        pd = self.add(f"PRODUCT_DEFINITION ( 'design', '', #{pdf}, #1 )")
        pds = self.add(f"PRODUCT_DEFINITION_SHAPE ( '', '', #{pd} )")
        origin = self.ax([0, 0, 0], [0, 0, 1], [1, 0, 0])
        sr = self.add(f"SHAPE_REPRESENTATION ( '{name}', ( #{origin} ), #1 )")
        self.add(f"SHAPE_DEFINITION_REPRESENTATION ( #{pds}, #{sr} )")
        ab = self.add("ADVANCED_BREP_SHAPE_REPRESENTATION ( '%s', ( %s ), #1 )" % (name, ", ".join(f"#{s}" for s in solids)))
        self.add(f"SHAPE_REPRESENTATION_RELATIONSHIP ( 'NONE', 'NONE', #{sr}, #{ab} )")
        return pd, sr, origin

    def assembly(self, name, parts):
        """parts: list of (pd, sr, origin_axis, M 4x4)"""
        root_pd, root_sr, root_ax = self.part(name, [])
        for k, (pd, sr, oax, M) in enumerate(parts):
            nauo = self.add(f"NEXT_ASSEMBLY_USAGE_OCCURRENCE ( '{k}', 'inst{k}', '', #{root_pd}, #{pd}, $ )")
            pds = self.add(f"PRODUCT_DEFINITION_SHAPE ( '', '', #{nauo} )")
            place = self.ax(M[:3, 3], M[:3, 2], M[:3, 0])
            idt = self.add(f"ITEM_DEFINED_TRANSFORMATION ( '', '', #{oax}, #{place} )")
            rr = self.add(f"( REPRESENTATION_RELATIONSHIP ( '', '', #{sr}, #{root_sr} ) "
                          f"REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION ( #{idt} ) SHAPE_REPRESENTATION_RELATIONSHIP ( ) )")
            self.add(f"CONTEXT_DEPENDENT_SHAPE_REPRESENTATION ( #{rr}, #{pds} )")

    def write(self, path):
        head = ("ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION (( 'KineSim benchmark' ), '1' );\n"
                "FILE_NAME ('bench.step', '2026-11-08T00:00:00', ( '' ), ( '' ), 'kinesim', 'kinesim', '' );\n"
                "FILE_SCHEMA (( 'AUTOMOTIVE_DESIGN' ));\nENDSEC;\nDATA;\n")
        with open(path, "w") as f:
            f.write(head)
            f.write("\n".join(self.lines))
            f.write("\nENDSEC;\nEND-ISO-10303-21;\n")

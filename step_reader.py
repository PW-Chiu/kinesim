"""Self-written ISO 10303-21 (STEP) reader: records, assembly tree, placements.
No external CAD library. numpy only."""
import re
import numpy as np

_REC = re.compile(r"#(\d+)\s*=\s*(.*?);\s*(?=#\d+\s*=|$)", re.S)
_TOK = re.compile(r"'(?:[^']|'')*'|#\d+|[A-Z_][A-Z0-9_]*|\.[A-Z0-9_]+\.|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?|[$*(),]")


def decode_str(s):
    s = s[1:-1].replace("''", "'")

    def x2(m):
        h = m.group(1)
        return bytes.fromhex(h).decode("utf-16-be", errors="replace")
    # raw 8-bit names (the file is read as latin-1) first, then the \X2\ escapes: decoding the escapes first
    # and pushing the result back through latin-1 dropped every CJK character of an escaped name
    if any(ord(ch) > 127 for ch in s):
        b = s.encode("latin-1", errors="ignore")
        for enc in ("utf-8", "gbk", "big5"):
            try:
                s = b.decode(enc)
                break
            except UnicodeDecodeError:
                pass
    return re.sub(r"\\X2\\([0-9A-Fa-f]+)\\X0\\", x2, s)


def parse_args(text):
    """Parse '(a, #1, (1.,2.), .T., 'x')' style text into nested python lists."""
    stack, cur = [], []
    for t in _TOK.findall(text):
        c = t[0]
        if t == "(":
            stack.append(cur)
            cur = []
        elif t == ")":
            done = cur
            cur = stack.pop()
            cur.append(done)
        elif t == ",":
            continue
        elif c == "#":
            cur.append(int(t[1:]))           # references are ints
        elif c == "'":
            cur.append(decode_str(t))
        elif c == ".":
            cur.append(t)                   # enum like .T.
        elif t in "$*":
            cur.append(None)
        elif c.isalpha() or c == "_":
            cur.append(("TYPE", t))
        else:
            cur.append(float(t))
    return cur


class Step:
    def __init__(self, path):
        txt = open(path, "rb").read().decode("latin-1")
        data = txt[txt.index("DATA;") + 5: txt.rindex("ENDSEC")]
        self.raw, self.types = {}, {}
        for m in _REC.finditer(data):
            i, body = int(m.group(1)), m.group(2).strip()
            self.raw[i] = body
            if body.startswith("("):
                for t in re.findall(r"([A-Z_][A-Z0-9_]*)\s*\(", body):
                    self.types.setdefault(t, []).append(i)
            else:
                t = body[: body.index("(")].strip()
                self.types.setdefault(t, []).append(i)
        self._cache = {}
        self.mm, self.unit_note = self._length_unit()

    # millimetres per file length unit: SI_UNIT(prefix, .METRE.) and CONVERSION_BASED_UNIT (inch, foot)
    _SI = {None: 1000.0, ".MILLI.": 1.0, ".CENTI.": 10.0, ".DECI.": 100.0, ".KILO.": 1e6, ".MICRO.": 1e-3,
           ".NANO.": 1e-6}

    def _unit_mm(self, u, depth=0):
        t, a = self.get(u)
        if t != "COMPLEX" or depth > 3:
            return None
        if "SI_UNIT" in a and len(a["SI_UNIT"]) >= 2 and a["SI_UNIT"][1] == ".METRE.":
            return self._SI.get(a["SI_UNIT"][0])
        if "CONVERSION_BASED_UNIT" in a:
            mw = a["CONVERSION_BASED_UNIT"][1]
            ma = self.args(mw)                    # LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE(25.4), #base)
            val = ma[0][0] if isinstance(ma[0], list) else ma[0]
            if isinstance(val, tuple):
                val = ma[1][0] if isinstance(ma[1], list) else None
            base = self._unit_mm(ma[-1], depth + 1)
            if isinstance(val, float) and base:
                return val * base
        return None

    def _length_unit(self):
        """the length unit of the file: every point and length is converted to millimetres, the unit all
        tolerances in the program are written in (a file in metres made every part 'touch' every other)"""
        found = {}
        for u in self.ids("LENGTH_UNIT"):
            try:
                f = self._unit_mm(u)
            except Exception:
                f = None
            if f:
                found[f] = found.get(f, 0) + 1
        if not found:
            return 1.0, "mm (assumed)"
        f = max(found, key=found.get)
        note = {1.0: "mm", 1000.0: "m", 10.0: "cm", 25.4: "inch", 304.8: "foot"}.get(round(f, 6), f"{f:g} mm")
        if len(found) > 1:
            note += f" (mixed units {sorted(found)}: most common used)"
        return f, note

    def length(self, x):
        return float(x) * self.mm

    def get(self, i):
        """-> (type, args) for simple entity, or ('COMPLEX', {type: args}) for complex."""
        r = self._cache.get(i)
        if r is not None:
            return r
        body = self.raw[i]
        if body.startswith("("):
            parts = {}
            toks = parse_args(body)[0]
            k = 0
            while k < len(toks):
                if isinstance(toks[k], tuple):
                    name = toks[k][1]
                    args = toks[k + 1] if k + 1 < len(toks) and isinstance(toks[k + 1], list) else []
                    parts[name] = args
                    k += 2
                else:
                    k += 1
            r = ("COMPLEX", parts)
        else:
            p = body.index("(")
            r = (body[:p].strip(), parse_args(body[p:])[0])
        self._cache[i] = r
        return r

    def type(self, i):
        return self.get(i)[0]

    def args(self, i):
        return self.get(i)[1]

    def ids(self, t):
        return self.types.get(t, [])

    # ---------------- geometry basics
    def point(self, i):
        p = np.array(self.args(i)[1], float)
        return p * self.mm if self.mm != 1.0 else p

    def direction(self, i):
        d = np.array(self.args(i)[1], float)
        return d / np.linalg.norm(d)

    def placement(self, i):
        """AXIS2_PLACEMENT_3D -> 4x4 matrix whose columns are x, y, z axes and origin."""
        a = self.args(i)
        o = self.point(a[1])
        z = self.direction(a[2]) if a[2] else np.array([0, 0, 1.0])
        x = self.direction(a[3]) if len(a) > 3 and a[3] else (np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0]))
        x = x - (x @ z) * z
        x /= np.linalg.norm(x)
        M = np.eye(4)
        M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = x, np.cross(z, x), z, o
        return M

    # ---------------- assembly structure
    def assembly(self):
        """Return list of leaf instances: (instance_path_name, product_name, brep_rep_id, 4x4 world matrix)."""
        pd_name = {}
        PDS = ("PRODUCT_DEFINITION", "PRODUCT_DEFINITION_WITH_ASSOCIATED_DOCUMENTS")   # the second: CATIA AP203
        for i in [i for t in PDS for i in self.ids(t)]:
            pdf = self.args(i)[2]
            prod = self.args(pdf)[2]
            pd_name[i] = self.args(prod)[0] or self.args(prod)[1]
        # PD -> shape representation
        pds_of_pd, pd_rep = {}, {}
        for i in self.ids("PRODUCT_DEFINITION_SHAPE"):
            d = self.args(i)[2]
            if self.type(d) in PDS:
                pds_of_pd[i] = d
        for i in self.ids("SHAPE_DEFINITION_REPRESENTATION"):
            pds, rep = self.args(i)
            if pds in pds_of_pd:
                pd_rep[pds_of_pd[pds]] = rep
        # shape rep -> brep reps (SHAPE_REPRESENTATION_RELATIONSHIP, simple form)
        rep_brep = {}
        for i in self.ids("SHAPE_REPRESENTATION_RELATIONSHIP"):
            t, a = self.get(i)
            if t == "COMPLEX":
                continue
            r1, r2 = a[2], a[3]
            for x, y in ((r1, r2), (r2, r1)):
                if self.type(y) == "ADVANCED_BREP_SHAPE_REPRESENTATION":
                    rep_brep.setdefault(x, []).append(y)
        for i in self.ids("ADVANCED_BREP_SHAPE_REPRESENTATION"):
            rep_brep.setdefault(i, []).append(i) if i not in rep_brep else None
        # NAUO + transforms
        nauo_tf = {}
        for i in self.ids("CONTEXT_DEPENDENT_SHAPE_REPRESENTATION"):
            rr, pds = self.args(i)
            parts = self.args(rr)
            rel = parts["REPRESENTATION_RELATIONSHIP"]
            tf = parts["REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION"][0]
            nauo = self.args(pds)[2]
            it = self.args(tf)
            A1, A2 = self.placement(it[2]), self.placement(it[3])
            rep1, rep2 = rel[2], rel[3]
            child_pd = self.args(nauo)[4]
            if pd_rep.get(child_pd) == rep1:            # rep1 = child  -> child frame item1 onto item2
                T = A2 @ np.linalg.inv(A1)
            else:                                       # rep1 = parent (SolidWorks) -> item2 onto item1
                T = A1 @ np.linalg.inv(A2)
            nauo_tf[nauo] = (T, rep1, rep2)
        children = {}
        for i in self.ids("NEXT_ASSEMBLY_USAGE_OCCURRENCE"):
            a = self.args(i)
            children.setdefault(a[3], []).append((i, a[4], a[1] or a[0]))
        child_set = {c for v in children.values() for _, c, _ in v}
        roots = [p for p in pd_name if p not in child_set]

        leaves = []

        def walk(pd, M, path):
            rep = pd_rep.get(pd)
            for b in rep_brep.get(rep, []) if rep is not None else []:
                leaves.append((path, pd_name.get(pd, "?"), b, M.copy()))
            for nauo, child, inst in children.get(pd, []):
                T, rep1, rep2 = nauo_tf.get(nauo, (np.eye(4), None, None))
                walk(child, M @ T, path + "/" + str(inst))

        for r in roots:
            walk(r, np.eye(4), pd_name[r])
        return leaves, roots, pd_name

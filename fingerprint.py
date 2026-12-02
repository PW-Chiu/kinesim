"""Fingerprints of parts, so that a new version of a STEP file can reuse whatever did not change.

A part's fingerprint covers its tessellated shape and where it sits (rounded to 1 um / 1e-6), not its name
or its position in the file: a part that kept its shape and place gives the same fingerprint even if other
parts were added or removed.  Contact results between two unchanged parts, the sweep of a machine whose
parts and surroundings are unchanged, and the work cycle of an unchanged station are then taken over from
the earlier run instead of being computed again.
"""
import hashlib
import os
import pickle

import numpy as np

REUSE_VER = "1"          # bump when the meaning of a stored result changes


def _rep_hash(L, r):
    cache = L.__dict__.setdefault("_rep_fp", {})
    if r not in cache:
        V, F = L.mesh[r][0], L.mesh[r][1]
        h = hashlib.sha1()
        h.update(np.round(np.asarray(V, float), 3).tobytes())
        h.update(np.asarray(F, np.int64).tobytes())
        cache[r] = h.digest()
    return cache[r]


def inst(L, i):
    """fingerprint of instance i (shape + placement).  The same part drawn twice in the same place gets
    #1, #2 ... in file order, so every instance has its own fingerprint."""
    fps = L.__dict__.get("_inst_fp")
    if fps is None:
        fps, seen = [], {}
        for k in range(len(L.inst)):
            _, _, r, M = L.inst[k]
            h = hashlib.sha1(_rep_hash(L, r))
            h.update(np.round(np.asarray(M, float)[:3, :4], 6).tobytes())
            f = h.hexdigest()[:20]
            n = seen.get(f, 0)
            seen[f] = n + 1
            fps.append(f if n == 0 else f"{f}#{n}")
        L._inst_fp = fps
    return fps[i]


def named(L, i):
    """shape + placement + name (names decide what is a fastener, a workpiece, a cylinder ...)"""
    return inst(L, i) + "|" + str(L.names[i])


def all_insts(L):
    return [inst(L, i) for i in range(len(L.inst))]


def digest(obj):
    """stable hash of nested lists / tuples / dicts of numbers and strings (numbers rounded)"""
    h = hashlib.sha1(REUSE_VER.encode())

    def walk(o):
        if isinstance(o, dict):
            h.update(b"{")
            for k in sorted(o, key=str):
                walk(k)
                walk(o[k])
            h.update(b"}")
        elif isinstance(o, (list, tuple)):
            h.update(b"[")
            for v in o:
                walk(v)
            h.update(b"]")
        elif isinstance(o, np.ndarray):
            walk(o.tolist())
        elif isinstance(o, (bool, np.bool_)):
            h.update(b"T" if o else b"F")
        elif isinstance(o, (int, np.integer)):
            h.update(b"i%d" % int(o))
        elif isinstance(o, (float, np.floating)):
            v = round(float(o), 4)
            h.update(("f%.4f" % (v if v != 0 else 0.0)).encode())      # -0.0 and 0.0 alike
        elif o is None:
            h.update(b"N")
        else:
            h.update(("s" + str(o)).encode())
    walk(obj)
    return h.hexdigest()


# ---------------------------------------------------------------- the earlier run to take results from
def prev_dir(wd):
    p = os.path.join(wd, "prev_job.txt")
    if os.path.exists(p):
        d = open(p, encoding="utf-8").read().strip()
        if d and os.path.isdir(d):
            return d
    return None


_loaded = {}


def prev_file(wd, name, keep=True):
    """an earlier run's stored results (loaded once per process; keep=False: not kept in memory)"""
    d = prev_dir(wd)
    if not d:
        return None
    p = os.path.join(d, name)
    if not keep:
        try:
            return pickle.load(open(p, "rb"))
        except Exception:
            return None
    if p not in _loaded:
        try:
            _loaded[p] = pickle.load(open(p, "rb"))
        except Exception:
            _loaded[p] = None
    return _loaded[p]


def pick_previous(wd, jobs_dir, min_share=0.3, log=print, accept=None):
    """among the finished jobs, the one sharing most parts with this file (at least min_share of them);
    written to prev_job.txt.  Needs leaves/meshes of this job (after meshing)."""
    from layout import Layout
    try:
        L = Layout(pickle.load(open(os.path.join(wd, "meshes.pkl"), "rb")),
                   pickle.load(open(os.path.join(wd, "leaves.pkl"), "rb")))
    except Exception:
        return None
    mine = set(all_insts(L))
    pickle.dump(sorted(mine), open(os.path.join(wd, "fps.pkl"), "wb"))
    if os.path.abspath(prev_dir(wd) or "") == os.path.abspath(os.path.join(wd, "_prev")):
        return prev_dir(wd)                 # a correction of this same job: its own earlier results
    best, share = None, 0.0
    me = os.path.abspath(wd)
    for j in os.listdir(jobs_dir):
        d = os.path.abspath(os.path.join(jobs_dir, j))
        if d == me or not os.path.exists(os.path.join(d, "fps.pkl")):
            continue
        if accept is not None:
            try:
                import json
                if not accept(json.load(open(os.path.join(d, "status.json"), encoding="utf-8"))):
                    continue
            except Exception:
                continue
        try:
            theirs = set(pickle.load(open(os.path.join(d, "fps.pkl"), "rb")))
        except Exception:
            continue
        s = len(mine & theirs) / max(1, len(mine))
        if s > share:
            best, share = d, s
    if best and share >= min_share:
        open(os.path.join(wd, "prev_job.txt"), "w", encoding="utf-8").write(best)
        log(f"與先前的 {os.path.basename(best)} 有 {share * 100:.0f}% 零件相同：沒變的部分直接沿用結果")
        return best
    return None

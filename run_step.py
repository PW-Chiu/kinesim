#!/usr/bin/env python3
"""One-command pipeline for a STEP assembly (no CAD library needed: numpy / scipy / matplotlib).

    python3 run_step.py  my_assembly.STEP  workdir/            # stages 1-4 (cached in workdir)
    python3 run_step.py  my_assembly.STEP  workdir/ --sweep 5:0 --step 3 --range 150
        -> sweep joint 0 of mechanism 5 (indices printed by stage 4)

Stages
 1 parse     : own ISO-10303-21 reader, assembly tree, placements          -> leaves.pkl
 2 mesh      : own B-Rep tessellator (plane/cyl/cone/sphere/torus/NURBS)   -> meshes.pkl
 3 contacts  : facing-surface contact detection, exact CAD normals         -> contacts.pkl
 4 mechanism : screw-theory DOF + design-intent rules + global mobility    -> mech.pkl
 5 sweep     : kinematic simulation (loops ok) + interference              -> sim_<m>_<j>.pkl
"""
import argparse
import collections
import os
import pickle
import time
import numpy as np

from step_reader import Step
from step_mesh import BrepMesher
from layout import Layout
from kinesim import screw_dof
import analyze_layout as al
from simulate import Sweeper


def stage_parse_mesh(step_path, wd, progress=None):
    if os.path.exists(f"{wd}/meshes.pkl") and os.path.exists(f"{wd}/leaves.pkl"):
        return
    t = time.time()
    s = Step(step_path)
    leaves, roots, names = s.assembly()
    pickle.dump(leaves, open(f"{wd}/leaves.pkl", "wb"))
    print(f"[1] parsed {len(s.raw)} records, {len(leaves)} part instances, length unit {s.unit_note}"
          f" ({time.time() - t:.1f}s)")
    reps = collections.OrderedDict()
    for _, n, r, _ in leaves:
        reps.setdefault(r, n)
    from assess import n_workers
    # each worker holds its own parsed copy of the file (about 7x the file size in memory)
    fsz = os.path.getsize(step_path) / 2 ** 30
    nw = n_workers(per_gb=max(0.4, 5.5 * fsz + 0.3))
    out = {}
    if nw > 1 and len(reps) >= 8:
        import parallel

        def cost(rep):                                # number of faces: the big parts start first
            try:
                return sum(len(s.args(s.args(it)[1])[1]) for it in s.args(rep)[1] if s.type(it) in ("MANIFOLD_SOLID_BREP", "BREP_WITH_VOIDS"))
            except Exception:
                return 0
        order = sorted(reps, key=cost, reverse=True)
        del s
        import gc
        gc.collect()
        print(f"    tessellating on {nw} workers")
        got, nfaces, nfail = parallel.run_mesh(step_path, order, nw, progress=(
            (lambda d, t: progress(d / t, f"網格化零件 {d}/{t}（{nw} 核心並行）")) if progress else None))
        for rep, name in reps.items():          # keep the original order
            if rep in got:
                V, F, surfs = got[rep]
                out[rep] = (V, F, surfs, name)
        stats = {"faces": nfaces, "failed": nfail}
    else:
        m = BrepMesher(s)
        for k, (rep, name) in enumerate(reps.items()):
            if progress:
                progress(k / max(1, len(reps)), f"網格化零件 {k + 1}/{len(reps)}：{name[:30]}")
            r = m.rep_mesh(rep)
            if r is not None:
                V, F, surfs = r
                out[rep] = (V, F, surfs, name)
        stats = m.stats
    # parts that are small assemblies (print-in-place hinges, motors, fans) -> one body per rigid piece
    import multibody
    # CATIA writes a whole sub-assembly as one part: its bodies far apart are separate bodies there (in a
    # SolidWorks multi-body part they are meant as one: a mirrored pair of cover plates)
    try:
        with open(step_path, "rb") as fh_:
            catia = b"CATIA" in fh_.read(4096).upper()
    except OSError:
        catia = False
    out, leaves2, nsplit = multibody.split(out, leaves, log=print, apart=catia)
    if nsplit:
        pickle.dump(leaves2, open(f"{wd}/leaves.pkl", "wb"))
    pickle.dump(out, open(f"{wd}/meshes.pkl", "wb"))
    print(f"[2] tessellated {len(out)} unique parts, faces {stats['faces']}, failed {stats['failed']}"
          f" ({time.time() - t:.1f}s)")


def _translated_copies(L, pairs):
    """pairs that are the same two parts in the same orientation, only shifted (identical rollers, bearings
    and brackets along a line): {representative pair: [the other pairs]}"""
    groups = {}
    for i, j in pairs:
        Mi, Mj = L.inst[i][3], L.inst[j][3]
        k = (L.inst[i][2], L.inst[j][2], np.round(Mi[:3, :3], 6).tobytes(), np.round(Mj[:3, :3], 6).tobytes(),
             np.round(Mj[:3, 3] - Mi[:3, 3], 3).tobytes())
        groups.setdefault(k, []).append((i, j))
    return {g[0]: g[1:] for g in groups.values()}


def _shift_contact(L, c, i0, i):
    """the contact of a representative pair moved onto a shifted copy (normals and face ids unchanged)"""
    d = L.inst[i][3][:3, 3] - L.inst[i0][3][:3, 3]
    c = dict(c)
    c["P"], c["Pb"] = c["P"] + d, c["Pb"] + d
    P = np.vstack([c["P"], c["Pb"]])
    N = np.vstack([c["N"], -c["Nb"]])
    try:
        c["type"], c["prims"], _ = screw_dof(P, N)
    except Exception:
        return None
    return c


def _slim(res):
    """contact samples stored as float32 points / normals and int32 face ids: half the file (138 -> 70 MB on
    a printer), half the load time of every later stage and worker; 0.1 um at 1 m is far below any tolerance"""
    out = {}
    for k, c in res.items():
        c = dict(c)
        for f in ("P", "N", "Pb", "Nb"):
            v = c.get(f)
            if isinstance(v, np.ndarray) and v.dtype == np.float64:
                c[f] = v.astype(np.float32)
        for f in ("fa", "fb"):
            v = c.get(f)
            if isinstance(v, np.ndarray) and v.dtype == np.int64 and (not len(v) or v.max() < 2**31):
                c[f] = v.astype(np.int32)
        out[k] = c
    return out


def stage_contacts(wd, progress=None, workers=None):
    if os.path.exists(f"{wd}/contacts.pkl"):
        return
    t = time.time()
    L = Layout(pickle.load(open(f"{wd}/meshes.pkl", "rb")), pickle.load(open(f"{wd}/leaves.pkl", "rb")))
    res = {}
    pairs = list(L.candidate_pairs())
    # pairs of parts that are unchanged since an earlier run of a similar file: take its answer
    import fingerprint as fpm
    fp = fpm.all_insts(L)
    keys = {(i, j): (fp[i], fp[j]) for i, j in pairs}
    reused = {}
    try:
        pmap = fpm.prev_file(wd, "contacts_fp.pkl", keep=False)
        if pmap:
            pres = fpm.prev_file(wd, "contacts.pkl", keep=False)
            pres = pres[1] if pres else {}
            for ij in pairs:
                o = pmap.get(keys[ij])
                if o is None and keys[ij] not in pmap:
                    continue
                reused[ij] = pres.get(tuple(o)) if o is not None else None
                if o is not None and reused[ij] is None:
                    del reused[ij]               # the earlier result is missing: compute it
    except Exception:
        reused = {}
    pmap = pres = None
    if reused:
        print(f"[3] contacts: {len(reused)} of {len(pairs)} part pairs unchanged since the earlier run")
        res.update({ij: c for ij, c in reused.items() if c is not None})
        pairs = [ij for ij in pairs if ij not in reused]

    def save_fp():
        try:
            pickle.dump({keys[ij]: (ij if ij in res else None) for ij in keys}, open(f"{wd}/contacts_fp.pkl", "wb"))
        except Exception:
            pass
    # shifted copies of the same pair computed once (3x fewer pairs on a conveyor line).  Off by default:
    # the joint type of a pair still depends on its random surface sample (45 of 3904 pairs of a production-line test model flip
    # between revolute and helical with another sample), so sharing samples changes results; switch it
    # on (KINESIM_CONTACT_COPIES=1) once that classification is sample-independent.
    copies = (_translated_copies(L, pairs) if os.environ.get("KINESIM_CONTACT_COPIES") == "1"
              else {ij: [] for ij in pairs})
    ncopy = sum(len(v) for v in copies.values())
    if ncopy:
        print(f"[3] contacts: {ncopy} of {len(pairs)} part pairs are shifted copies of another pair")
    pairs = list(copies)

    def add_copies(got):
        for ij, c in list(got.items()):
            for i, j in copies.get(ij, ()):
                c2 = _shift_contact(L, c, ij[0], i)
                if c2 is not None:
                    res[(i, j)] = c2
    from assess import n_workers
    nw = workers if workers is not None else n_workers(per_gb=0.8)
    if nw > 1 and len(pairs) > 200:
        import parallel
        got = parallel.run_contacts(wd, pairs, nw, progress=(lambda d, t: progress(d / t, f"檢查零件接觸 {d}/{t}（{nw} 核心並行）")) if progress else None)
        res.update(got)
        add_copies(got)
        res = {k: res[k] for k in sorted(res)}
        pickle.dump((L.names, _slim(res)), open(f"{wd}/contacts.pkl", "wb"))
        save_fp()
        print(f"[3] contacts {len(res)} ({time.time() - t:.0f}s, {nw} workers)")
        return
    got = {}
    for k, (i, j) in enumerate(pairs):
        if progress and k % 50 == 0:
            progress(k / max(1, len(pairs)), f"檢查零件接觸 {k}/{len(pairs)}")
        c = L.pair_contact(i, j)
        if c is None:
            continue
        P = np.vstack([c["P"], c["Pb"]])
        N = np.vstack([c["N"], -c["Nb"]])
        try:
            c["type"], c["prims"], _ = screw_dof(P, N)
        except Exception:
            continue
        got[(i, j)] = c
    res.update(got)
    add_copies(got)
    res = {k: res[k] for k in sorted(res)}
    pickle.dump((L.names, _slim(res)), open(f"{wd}/contacts.pkl", "wb"))
    save_fp()
    print(f"[3] contacts {len(res)} ({time.time() - t:.0f}s)")


def stage_mechanism(wd):
    L, res = al.load(wd)
    A = al.analyze(L, res, log=lambda *a: print("   ", *a))
    M = al.mechanisms(L, A)
    pickle.dump((A, M), open(f"{wd}/mech.pkl", "wb"))
    print(f"[4] mechanisms {len(M)}")
    for k, m in enumerate(M):
        print(f"  #{k}: DOF {m['dof']}, {len(m['groups'])} bodies, {len(m['joints'])} joints, "
              f"ground = {al.gname(A, m['ground'], 2)}")
        for i, j in enumerate(m["joints"][:12]):
            print(f"      j{i}: {j['kind']} {j['label']}: {al.gname(A, j['g1'], 2)[:28]} <-> {al.gname(A, j['g2'], 2)[:28]}")
    return L, res, A, M


def stage_sweep(wd, L, res, A, M, spec, step, rng):
    mi, ji = map(int, spec.split(":"))
    m = M[mi]
    S = Sweeper(L, A, res, m, m["joints"][ji])
    out = S.sweep(step, rng)
    pickle.dump(out, open(f"{wd}/sim_{mi}_{ji}.pkl", "wb"))
    unit = "°" if m["joints"][ji]["kind"] == "R" else " mm"
    for k in "+-":
        o = out[k]
        w = sorted({(L.names[a], L.names[b]) for a, b in o.get("with", [])})[:3]
        print(f"[5] {k}: limit {o['limit']:.2f}{unit}  {o['reason']}  {w}")
    if out.get("initial"):
        print("    initial CAD overlaps:", sorted({(L.names[a], L.names[b]) for a, b in out["initial"]})[:5])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step")
    ap.add_argument("workdir")
    ap.add_argument("--sweep", help="mechanism:joint, e.g. 5:0")
    ap.add_argument("--step", type=float, default=5.0)
    ap.add_argument("--range", type=float, default=360.0)
    a = ap.parse_args()
    os.makedirs(a.workdir, exist_ok=True)
    stage_parse_mesh(a.step, a.workdir)
    stage_contacts(a.workdir)
    L, res, A, M = stage_mechanism(a.workdir)
    if a.sweep:
        stage_sweep(a.workdir, L, res, A, M, a.sweep, a.step, a.range)

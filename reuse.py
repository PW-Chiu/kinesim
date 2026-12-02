"""Design-reuse inference: a verified mechanism is transferred to other copies of the same design.
Each rigid body is matched separately (copies may sit in a different pose)."""
import collections
import numpy as np


def match_body(L, insts, used, tol_t=1.5, tol_r=1e-3):
    """Find other placements of the rigid body `insts`. Returns list of (T, matched instance list)."""
    reps = collections.defaultdict(list)
    for j in range(len(L.inst)):
        if j not in used:
            reps[L.inst[j][2]].append(j)
    # anchor = the body's instance with the rarest representation
    anchor = min(insts, key=lambda i: len(reps[L.inst[i][2]]))
    Ma = L.inst[anchor][3]
    found = []
    for cand in reps[L.inst[anchor][2]]:
        if cand in insts:
            continue
        T = L.inst[cand][3] @ np.linalg.inv(Ma)
        match, ok = [], 0
        for i in insts:
            target = T @ L.inst[i][3]
            best = None
            for j in reps[L.inst[i][2]]:
                Mj = L.inst[j][3]
                if np.linalg.norm(Mj[:3, 3] - target[:3, 3]) < tol_t:
                    best = j
                    break
            if best is not None:
                match.append(best)
                ok += 1
        if ok >= 0.8 * len(insts):
            found.append((T, match, ok / len(insts)))
    return found


def transfer(L, mech_groups, Agroups, N, joints, ground):
    """mech_groups: body ids of a verified mechanism. Returns list of transferred mechanisms."""
    bodies = {g: [x for x in Agroups[g] if x < N] for g in mech_groups}
    used = {x for v in bodies.values() for x in v}
    per_body = {}
    for g, insts in bodies.items():
        if g == ground:
            # the frame is big: match only its parts near the moving bodies
            mov = [x for h, v in bodies.items() if h != g for x in v]
            lo, hi = L.lo[mov].min(0) - 300, L.hi[mov].max(0) + 300
            insts = [x for x in insts if np.all(L.lo[x] <= hi) and np.all(L.hi[x] >= lo)]
        per_body[g] = match_body(L, insts, used)
    # assemble copies: choose for each body the placement closest to the ground placement
    out = []
    for Tg, mg, sg in per_body[ground]:
        copy = {"ground": (Tg, mg, sg)}
        okc = True
        for g in mech_groups:
            if g == ground:
                continue
            if not per_body[g]:
                okc = False
                break
            c0 = Tg[:3, 3]
            Tb, mb, sb = min(per_body[g], key=lambda x: np.linalg.norm(x[0][:3, 3] - c0))
            copy[g] = (Tb, mb, sb)
        if okc:
            out.append(copy)
    return out

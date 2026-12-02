"""Drag chains (cable carriers) for the viewer.

A drag chain is drawn in one position.  When the carriage it is fixed to moves, the chain rolls: the run on
the fixed side gets longer by half the travel, the bend moves half the travel, the run on the carriage side
gets shorter by the same half.  The links keep their place along the chain (they do not stretch).

Here the chain is read once from the model: its links in order from the fixed end to the moving end, the
body each end is screwed to, the straight run at the fixed end.  The viewer moves the links every frame
from how far the moving end's body has gone relative to the fixed end's body.
"""
import re
import collections
import numpy as np

LINK = re.compile(r"chain\s*link|拖鏈節|拖链节|鏈節|链节", re.I)
FIXED = re.compile(r"(?<!un)fixed\s*end|固定端", re.I)
FREE = re.compile(r"unfixed\s*end|moving\s*end|活動端|活动端", re.I)
FLEXISH = re.compile(r"chain|link|(?:un)?fixed\s*end|cable|wire|belt|拖鏈|拖链", re.I)


def view_data(L, A, log=print):
    N = A["N"]
    names = [str(n) for n in L.names[:N]]
    links = [i for i in range(N) if LINK.search(names[i])]
    ends = [i for i in range(N) if FIXED.search(names[i]) or FREE.search(names[i])]
    if not links or len(ends) < 2:
        return []
    gid = {x: g for g, xs in A["groups"].items() for x in xs}
    touch = collections.defaultdict(set)
    for (i, k) in A["res_keys"]:
        touch[i].add(k)
        touch[k].add(i)
    ctr = lambda i: (L.lo[i] + L.hi[i]) / 2
    C = np.array([ctr(i) for i in links])
    size = float(np.median([np.sort(L.hi[i] - L.lo[i])[1] for i in links]))   # link pitch ~ its middle size
    # links into chains: neighbours closer than 1.5 link pitches
    from scipy.spatial import cKDTree
    tr = cKDTree(C)
    adj = collections.defaultdict(set)
    for a, b in tr.query_pairs(1.5 * size):
        adj[a].add(b)
        adj[b].add(a)
    seen, out = set(), []
    for s0 in range(len(links)):
        if s0 in seen:
            continue
        comp, st = {s0}, [s0]
        while st:
            for q in adj[st.pop()] - comp:
                comp.add(q)
                st.append(q)
        seen |= comp
        comp = sorted(comp)
        if len(comp) < 3:
            continue
        cc = C[comp]
        # the ends belonging to this chain: nearest to the chain's tips
        de = [(float(np.min(np.linalg.norm(cc - ctr(e), axis=1))), e) for e in ends]
        de = [x for x in sorted(de) if x[0] < 2.5 * size]
        fx = next((e for d_, e in de if FIXED.search(names[e])), None)
        fr = next((e for d_, e in de if FREE.search(names[e])), None)
        if fx is None or fr is None:
            continue
        # order the links walking from the fixed end
        order, cur, left = [], ctr(fx), set(range(len(comp)))
        while left:
            k = min(left, key=lambda q: np.linalg.norm(cc[q] - cur))
            if order and np.linalg.norm(cc[k] - cur) > 2.5 * size:
                break
            order.append(k)
            left.discard(k)
            cur = cc[k]
        if len(order) < len(comp) * 0.8:
            continue
        pts = [ctr(fx)] + [cc[k] for k in order] + [ctr(fr)]
        ids = [fx] + [links[comp[k]] for k in order] + [fr]
        def straight(P):
            """direction and length of the straight run a path starts with"""
            seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
            s = np.r_[0.0, np.cumsum(seg)]
            u = P[min(3, len(P) - 1)] - P[0]
            u /= np.linalg.norm(u)
            L1 = 0.0
            for k in range(1, len(P)):
                t_ = P[k] - P[k - 1]
                if np.linalg.norm(t_) < 1e-9:
                    continue
                if (t_ / np.linalg.norm(t_)) @ u < np.cos(np.radians(8)):
                    break
                L1 = s[k]
            return s, u, L1
        P = np.array(pts)
        s, u, L1 = straight(P)
        s2, u2, L2 = straight(P[::-1])
        swap = L2 > L1           # roll it from whichever end has the straight run (that run lies along the travel)
        if swap:
            P, s, u, L1 = P[::-1].copy(), s2, u2, L2
            ids = ids[::-1]
        # the plane the chain bends in
        w = P - P.mean(0)
        nrm = np.linalg.svd(w, full_matrices=False)[2][2]

        def body_of(e):                 # the solid body an end is screwed to (not the chain, not its screws)
            best, seen_ = None, {e}
            frontier = [e]
            for _ in range(3):
                nxt = []
                for x in frontier:
                    for k in touch[x]:
                        if k in seen_ or k >= N:
                            continue
                        seen_.add(k)
                        if FLEXISH.search(names[k]):
                            continue
                        g = gid.get(k)
                        if g is not None and len(A["groups"][g]) > 2:
                            sz = float(np.prod(L.hi[k] - L.lo[k] + 1))
                            if best is None or sz > best[0]:
                                best = (sz, k)
                        nxt.append(k)
                frontier = nxt
                if best:
                    break
            return best[1] if best else None
        ba, bb = body_of(fx), body_of(fr)
        if swap:
            ba, bb = bb, ba
        if ba is None or bb is None:
            continue
        out.append(dict(fixed_part=int(ba), free_part=int(bb), ids=[int(i) for i in ids],
                        rest=P.tolist(), s=s.tolist(), u=u.tolist(), L1=float(L1), normal=nrm.tolist()))
        log(f"drag chain: {len(ids) - 2} links, {s[-1]:.0f} mm, fixed to {names[ba]}, moving with {names[bb]}")
    return out

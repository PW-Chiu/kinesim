"""Multi-core execution for the two heavy stages (contact detection, motion sweeps).

Uses the 'spawn' start method everywhere (the only one on Windows), so workers are fresh
processes that load the meshes from the job folder once, then take tasks one at a time.
"""
import io
import multiprocessing as mp
import os
import pickle
import sys
import tempfile
import time

_W = {}


def _quiet():
    # windowed exe / pythonw: no console; also keep numpy from oversubscribing the cores
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
    sys.stderr = sys.stdout


def _load_layout(wd, ghosts=(), flex=False):
    from layout import Layout
    import numpy as np
    L = Layout(pickle.load(open(os.path.join(wd, "meshes.pkl"), "rb")),
               pickle.load(open(os.path.join(wd, "leaves.pkl"), "rb")))
    import fused                                  # the same split parts as the main process (from splits.pkl)
    fused.apply(wd, L, None, log=lambda *a: None)
    for g in ghosts:
        L.lo[g] = np.full(3, 1e9)
        L.hi[g] = np.full(3, 1e9 + 1)
    if flex:                     # sweeps: belts / cables / drag chains are no obstacles
        from assess import hide_flex
        hide_flex(L)
    return L


def _ctx():
    return mp.get_context("spawn")


# ------------------------------------------------------------------ per-worker memory ceiling
def _limit_memory(gb):
    """Windows: put this process in a job object whose committed memory may not pass gb, so a runaway
    allocation raises MemoryError in the worker instead of pushing the whole computer into the page
    file (v36.5: one tessellation asked for 25 GB and the machine stopped responding).  Elsewhere: no-op."""
    if os.name != "nt" or not gb:
        return False
    try:
        import ctypes
        from ctypes import wintypes as W

        class BL(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", W.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", W.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", W.DWORD), ("SchedulingClass", W.DWORD)]

        class EL(ctypes.Structure):
            _fields_ = [("Basic", BL), ("Io", ctypes.c_uint64 * 6), ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = W.HANDLE
        k32.GetCurrentProcess.restype = W.HANDLE
        job = k32.CreateJobObjectW(None, None)
        if not job:
            return False
        el = EL()
        el.Basic.LimitFlags = 0x100                     # JOB_OBJECT_LIMIT_PROCESS_MEMORY
        el.ProcessMemoryLimit = int(gb * 2 ** 30)
        if not k32.SetInformationJobObject(W.HANDLE(job), 9, ctypes.byref(el), ctypes.sizeof(el)):
            return False
        return bool(k32.AssignProcessToJobObject(W.HANDLE(job), W.HANDLE(k32.GetCurrentProcess())))
    except Exception:
        return False


def _total_mem_gb():
    try:
        if os.name == "nt":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("l", ctypes.c_ulong), ("m", ctypes.c_ulong), ("t", ctypes.c_ulonglong), ("a", ctypes.c_ulonglong),
                            ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong),
                            ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]
            s = MS()
            s.l = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
            return s.t / 2 ** 30
    except Exception:
        pass
    return 16.0


def _worker_cap_gb(n):
    """memory one of n workers may commit.  The ceiling is there to stop a runaway (the 25 GB request of
    v36.5), not to ration normal work, which on a busy computer may need more than is free right now (the
    page file absorbs it, as before): twice the fair share of what is free, but at least half and at most
    60 % of the installed memory (16 GB laptop: 8 - 9.6 GB).  A quarter (4 GB) was too tight: the Trident Z
    sweep peaks just above 4 GB, was stopped, and had to run again alone at the end (+7 min).
    KINESIM_WORKER_GB overrides (0 = none)."""
    env = os.environ.get("KINESIM_WORKER_GB")
    if env is not None:
        return float(env)
    from assess import _avail_mem_gb
    tot = _total_mem_gb()
    share = 2.0 * (_avail_mem_gb() - 0.5) / max(1, n)
    return min(0.6 * tot, max(0.5 * tot, share))


def _init_capped(cap_gb, initializer, initargs):
    _limit_memory(cap_gb)
    os.environ["KINESIM_MEM_CAPPED"] = "1"     # MemoryError is passed up (assess.sweep_driver) so it can be retried
    if initializer:
        initializer(*initargs)


class _OOM:
    """returned in place of a result when the task ran into the worker's memory ceiling"""


def _guarded(func, item):
    try:
        return func(item)
    except MemoryError:
        import gc
        gc.collect()
        return _OOM


def pool_map(nw, func, items, initializer=None, initargs=(), on_fail=None, log=None):
    """results of func(item) for every item, in the order they finish, on nw worker processes.

    If a worker dies (out of memory: the operating system kills it), the items not finished yet are run
    again with half as many workers, down to one.  An item that kills even a lone worker is given up:
    on_fail(item, error) gives its replacement result (or None to drop it).  multiprocessing.Pool would
    wait forever for the dead worker's item instead.

    Every worker runs under a memory ceiling (_worker_cap_gb).  An item that hits it is retried the same
    way (fewer workers, so a higher ceiling); on a lone worker it is given up through on_fail."""
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from concurrent.futures.process import BrokenProcessPool
    todo = list(items)
    while todo:
        n = max(1, min(nw, len(todo)))
        done, broken, oom = set(), False, 0
        cap = _worker_cap_gb(n)
        ex = ProcessPoolExecutor(n, mp_context=_ctx(), initializer=_init_capped, initargs=(cap, initializer, initargs))
        try:
            futs = {ex.submit(_guarded, func, it): k for k, it in enumerate(todo)}
            for f in as_completed(futs):
                k = futs[f]
                try:
                    r = f.result()
                except BrokenProcessPool:
                    broken = True
                    break
                except Exception as e:           # the task itself failed: not a reason to stop the others
                    r = on_fail(todo[k], e) if on_fail else None
                if r is _OOM:
                    if n > 1:                    # again later with fewer workers / more memory each
                        oom += 1
                        continue
                    if log:
                        log(f"a task needed more than {cap:.1f} GB of memory and was skipped: {str(todo[k])[:80]}")
                    r = on_fail(todo[k], MemoryError(f"over {cap:.1f} GB")) if on_fail else None
                done.add(k)
                if r is not None:
                    yield r
        except BrokenProcessPool:
            broken = True
        finally:
            ex.shutdown(wait=True, cancel_futures=True)
        rest = [it for k, it in enumerate(todo) if k not in done]
        if not broken:
            if not rest:
                break
            if log:
                log(f"{oom} tasks hit the {cap:.1f} GB per-worker memory ceiling: again on {max(1, n // 2)} cores")
            nw = max(1, n // 2)
            todo = rest
            continue
        if n == 1 and rest:                      # one worker, run in order: the first unfinished item is the one
            bad, rest = rest[0], rest[1:]
            if log:
                log(f"a task ran out of memory even on its own and was skipped: {str(bad)[:80]}")
            r = on_fail(bad, MemoryError("worker killed")) if on_fail else None
            if r is not None:
                yield r
        elif log:
            log(f"a worker process stopped (out of memory?): {len(rest)} tasks again on {max(1, n // 2)} cores")
        nw = max(1, n // 2)
        todo = rest


def _env():
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(k, "1")


# ------------------------------------------------------------------ contacts
def _init_contacts(wd, here):
    _quiet()
    sys.path.insert(0, here)
    _W["L"] = _load_layout(wd)


def _contact_chunk(pairs):
    import numpy as np
    from kinesim import screw_dof
    L = _W["L"]
    out = []
    for i, j in pairs:
        c = L.pair_contact(i, j)
        if c is None:
            continue
        P = np.vstack([c["P"], c["Pb"]])
        N = np.vstack([c["N"], -c["Nb"]])
        try:
            c["type"], c["prims"], _ = screw_dof(P, N)
        except Exception:
            continue
        out.append(((i, j), c))
    return len(pairs), out


def run_contacts(wd, pairs, nw, progress=None, chunk=40):
    """yields nothing; returns dict of contacts. progress(done_pairs, total_pairs)"""
    _env()
    here = os.path.dirname(os.path.abspath(__file__))
    chunks = [pairs[k:k + chunk] for k in range(0, len(pairs), chunk)]
    res, done = {}, 0
    for n, out in pool_map(nw, _contact_chunk, chunks, _init_contacts, (wd, here), on_fail=lambda c, e: None):
            done += n
            res.update(out)
            if progress:
                progress(done, len(pairs))
    return {k: res[k] for k in sorted(res)}     # same order as the sequential version


# ------------------------------------------------------------------ sweeps
def _init_sweeps(pack_path, here):
    _quiet()
    sys.path.insert(0, here)
    wd, ghosts, A, mechs, plan, res = pickle.load(open(pack_path, "rb"))
    L = _load_layout(wd, ghosts, flex=True)
    L._wd = wd
    from assess import _set_inst_pose, apply_ignores
    for x, M in A.get("relocate", {}).items():
        _set_inst_pose(L, x, M)
    apply_ignores(L, A, log=lambda *a: None)          # the user's "not an obstacle" parts
    try:
        import workpiece, json as _json
        ovp = os.path.join(wd, "overrides.json")
        workpiece.install(wd, overrides=_json.load(open(ovp, encoding="utf-8")) if os.path.exists(ovp) else None)
    except Exception:
        pass
    _W.update(L=L, A=A, mechs=mechs, plan=plan, res=res, cache={})
    import gpu
    gpu.enable()


def _sweep_task(task):
    prof_dir = os.environ.get("KINESIM_PROFILE")          # development: one cProfile dump per sweep
    if prof_dir:
        import cProfile
        pr = cProfile.Profile()
        pr.enable()
        try:
            return _sweep_task_run(task)
        finally:
            pr.disable()
            pr.dump_stats(os.path.join(prof_dir, f"sweep_{task[0]}_{task[1]}_{os.getpid()}.prof"))
    return _sweep_task_run(task)


def _sweep_task_run(task):
    import assess
    mi, di = task
    # what this worker is sweeping now, for the progress page ("now sweeping: ... for 3 min"): a long
    # sweep (a gear train, a big frame) otherwise leaves the count standing still with no sign of life
    beat = os.path.join(_W["L"]._wd, "_running", f"{os.getpid()}.json")
    try:
        import json as _json
        import analyze_layout as _al
        m_ = _W["mechs"][mi]
        j = m_["joints"][di]
        g_ = j["g1"] if j["g2"] == m_["ground"] else j["g2"]          # the side that moves, not the frame
        os.makedirs(os.path.dirname(beat), exist_ok=True)
        with open(beat, "w", encoding="utf-8") as f_:
            _json.dump({"t": time.time(), "label": str(j.get("label", ""))[:16], "parts": _al.gname(_W["A"], g_, 2)[:40]}, f_, ensure_ascii=False)
    except Exception:
        pass
    try:
        import native
        native.share_threads(os.path.dirname(beat), force=True)
    except Exception:
        pass
    try:
        rec, line = assess.sweep_driver(_W["L"], _W["A"], _W["res"], _W["mechs"][mi], mi, _W["plan"][mi][1], di, _W["cache"])
    except MemoryError:
        raise                  # pool_map runs it again with fewer workers (more memory each)
    except Exception as e:
        rec, line = dict(mech=mi, driver=_W["mechs"][mi]["joints"][di]["label"], status="error",
                         note=repr(e)[:120], parts=""), f"[{mi}] error {e!r}"[:160]
    finally:
        try:
            os.remove(beat)
        except OSError:
            pass
    return task, rec, line


def run_sweeps(L, A, res, mechs, plan, tasks, nw):
    """generator of (task, record, log line) as workers finish"""
    _env()
    here = os.path.dirname(os.path.abspath(__file__))
    # workers only need the face ids of the initial contacts, not the sample points (saves ~0.5 GB each)
    slim = res          # already reduced to face ids by assess._assess_loop
    plan_s = {k: (None, list(v[1])) for k, v in plan.items()}
    fd, pack = tempfile.mkstemp(suffix=".pkl", dir=L._wd)
    os.close(fd)
    try:
        pickle.dump((L._wd, list(A.get("ghosts", [])), A, mechs, plan_s, slim), open(pack, "wb"))
        # interleave mechanisms so the expensive ones do not all land at the end
        order = sorted(range(len(tasks)), key=lambda k: (tasks[k][1], tasks[k][0]))
        def failed(task, e):
            mi, di = task
            return task, dict(mech=mi, driver=mechs[mi]["joints"][di]["label"], status="error",
                              note="記憶體不足，未能評估", parts=""), f"[{mi}] skipped: {e!r}"[:160]
        for out in pool_map(min(nw, len(tasks)), _sweep_task, [tasks[k] for k in order], _init_sweeps, (pack, here),
                            on_fail=failed):
            yield out
    finally:
        try:
            os.remove(pack)
        except OSError:
            pass


# ------------------------------------------------------------------ tessellation
def _init_mesh(step_path, here):
    _quiet()
    sys.path.insert(0, here)
    from step_reader import Step
    from step_mesh import BrepMesher
    _W["mesher"] = BrepMesher(Step(step_path))


def _mesh_task(rep):
    m = _W["mesher"]
    before = (m.stats["faces"], m.stats["failed"])
    try:
        r = m.rep_mesh(rep)
    except Exception:
        r = None
    return rep, r, m.stats["faces"] - before[0], m.stats["failed"] - before[1]


def run_mesh(step_path, reps, nw, progress=None):
    """tessellate unique part representations on nw cores; every worker parses the STEP file once.
    Returns ({rep: (V, F, surfs)}, faces, failed)."""
    _env()
    here = os.path.dirname(os.path.abspath(__file__))
    out, faces, failed = {}, 0, 0
    for k, (rep, r, nf, nfail) in enumerate(pool_map(min(nw, len(reps)), _mesh_task, reps, _init_mesh, (step_path, here),
                                                      on_fail=lambda rp, e: (rp, None, 0, 1))):
            faces += nf
            failed += nfail
            if r is not None:
                out[rep] = r
            if progress:
                progress(k + 1, len(reps))
    return out, faces, failed

"""Benchmark harness: generate -> STEP -> full pipeline -> score against closed-form truth."""
import json, os, sys, time, pickle, traceback
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import run_step
import analyze_layout as al
from simulate import Sweeper
from bench.generators import FAMILIES, solve_fourbar, lever_angle

ROOT = os.environ.get("KINESIM_BENCH_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"))
DEBUG = False


def rel_pose(poses, g_ref, g):
    Rg, tg = poses[g_ref]
    Rb, tb = poses[g]
    return Rg.T @ Rb, Rg.T @ (tb - tg)


def angle_about(R, d):
    x = np.cross(d, [1.0, 0, 0] if abs(d[0]) < 0.9 else [0, 1.0, 0])
    x /= np.linalg.norm(x)
    v = R @ x
    return np.degrees(np.arctan2(v @ np.cross(d, x), v @ x))


def run_case(family, seed, names, mode, c, quiet=True):
    rng = np.random.default_rng(seed)
    gen = FAMILIES[family]
    case = gen(rng, names=names, mode=mode, c=c) if family != "slider_stop" else gen(rng, names=names, c=c)
    tag = f"{family}_{names}_{mode}_c{c}_s{seed}"
    wd = f"{ROOT}/{tag}"
    os.makedirs(wd, exist_ok=True)
    truth = case.write(f"{wd}/case.step")
    out = {"case": tag, "family": family, "names": names, "mode": mode, "c": c}
    log = (lambda *a: None) if quiet else print
    for f in ("meshes.pkl", "leaves.pkl", "contacts.pkl"):
        if os.path.exists(f"{wd}/{f}"):
            os.remove(f"{wd}/{f}")
    import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        run_step.stage_parse_mesh(f"{wd}/case.step", wd)
        run_step.stage_contacts(wd)
        L, res = al.load(wd)
        A = al.analyze(L, res, log=log)
        M = al.mechanisms(L, A)
    nm2i = {}
    for i, n in enumerate(L.names):
        nm2i.setdefault(n, []).append(i)
    inst = {k: nm2i[v][0] for k, v in truth["part_names"].items() if v in nm2i}
    uf = A["uf"]
    g = {k: uf.f(i) for k, i in inst.items()}
    a_, b_ = truth["input"][0], truth["input"][1]
    mech = [m for m in M if g[b_] in m["groups"] and g[a_] in m["groups"]]
    out["mech_found"] = bool(mech)
    if not mech:
        out["dof"] = None
        out["dof_ok"] = False
        out["joints_ok"] = 0
        out["joints_total"] = len(truth["joints"])
        return out
    m = mech[0]
    out["dof"] = m["dof"]
    out["dof_ok"] = m["dof"] == truth["dof"]
    # joints
    ok = 0
    errs = []
    for tj in truth["joints"]:
        ga, gb = g.get(tj["a"]), g.get(tj["b"])
        dw = np.asarray(tj["d_w"]); pw = np.asarray(tj["p_w"])
        kinds = ("P", "C") if tj["type"] == "P" else (tj["type"],)
        cand = [j for j in m["joints"] if {j["g1"], j["g2"]} == {ga, gb} and j["kind"] in kinds]
        best = None
        for j in cand:
            if tj["type"] == "K":                     # a cam pair has no fixed axis: its contact moves
                best = (0.0, 0.0)
                break
            ang = np.degrees(np.arccos(min(1.0, abs(float(np.asarray(j["d"]) @ dw)))))
            off = 0.0 if tj["type"] == "P" else float(np.linalg.norm(np.cross(np.asarray(j["p"]) - pw, dw)))
            if best is None or ang + off < best[0] + best[1]:
                best = (ang, off)
        if best is not None:
            ok += 1
            errs.append(best)
    out["joints_ok"], out["joints_total"] = ok, len(truth["joints"])
    out["axis_err_deg"] = max([e[0] for e in errs], default=None)
    out["axis_off_mm"] = max([e[1] for e in errs], default=None)
    # drive
    gi, go = g[a_], g[b_]
    dj = [j for j in m["joints"] if {j["g1"], j["g2"]} == {gi, go}]
    if not dj or not out["dof_ok"]:
        return out
    drv = dj[0]
    G = truth["G"]
    if truth["kind"] in ("angle", "slide"):
        S = Sweeper(L, A, res, m, drv)
        poses = {q: (np.eye(3), np.zeros(3)) for q in m["groups"]}
        din = np.asarray([tj for tj in truth["joints"] if {tj["a"], tj["b"]} == {a_, b_}][0]["d_w"])
        prm = truth["params"]
        worst = 0.0
        prev_in = 0.0
        acc_in = 0.0
        step = np.radians(3.0)
        if np.asarray(drv["d"]) @ din < 0:
            step = -step
        x0 = None
        if DEBUG:
            print("drv", drv["g1"], drv["g2"], "gi", gi, "go", go, "d.din", float(np.asarray(drv["d"]) @ din), "step", step,
                  "ground", m["ground"])
        for k in range(120):
            r = S.step(poses, step)
            if r is None:
                out["kin_fail"] = f"locked at step {k}"
                break
            poses = r[0]
            Rr, tr = rel_pose(poses, gi, go)
            th_in = angle_about(Rr, din)
            if DEBUG and k < 6: print("dbg", k, round(th_in, 3), [round(float(np.degrees(np.arccos(np.clip((np.trace(poses[q][0]) - 1) / 2, -1, 1)))), 2) for q in m["groups"]])
            dlt = (th_in - prev_in + 180) % 360 - 180
            acc_in += dlt
            prev_in = th_in
            th2 = (truth["params"].get("th2", truth["params"].get("th")) + np.radians(acc_in))
            o_a, o_b = truth["output"][0], truth["output"][1]
            Ro, to = rel_pose(poses, g[o_a], g[o_b])
            if truth["kind"] == "angle":
                th4 = solve_fourbar(prm["a"], prm["b"], prm["c"], prm["d"], th2)
                meas = prm["th4"] + np.radians(angle_about(Ro, din))
                err = abs((np.degrees(meas - th4) + 180) % 360 - 180)
            else:
                d_s = G[:3, :3] @ np.array([1.0, 0, 0])
                x = prm["r"] * np.cos(th2) + np.sqrt(prm["l"] ** 2 - (prm["r"] * np.sin(th2) - prm["e"]) ** 2)
                meas = prm["x"] + to @ d_s
                err = abs(meas - x)
            worst = max(worst, err)
        out["kin_err"] = worst
        out["kin_unit"] = "deg" if truth["kind"] == "angle" else "mm"
        out["turned_deg"] = abs(acc_in)
    elif truth["kind"] == "stroke":
        S = Sweeper(L, A, res, m, drv)
        poses = {q: (np.eye(3), np.zeros(3)) for q in m["groups"]}
        prm = truth["params"]
        u = np.asarray([tj for tj in truth["joints"] if tj["type"] == "P"][0]["d_w"])
        step = 1.0 if np.asarray(drv["d"]) @ u > 0 else -1.0
        worst, sgot = 0.0, 0.0
        gl, gg = g["lever"], g["ground"]
        zax = np.asarray([tj for tj in truth["joints"] if {tj["a"], tj["b"]} == {"ground", "lever"}][0]["d_w"])
        for sgn in (+1, -1):
            poses = {q: (np.eye(3), np.zeros(3)) for q in m["groups"]}
            for k in range(30):
                r = S.step(poses, sgn * step)
                if r is None:
                    out["kin_fail"] = f"locked at {k}"
                    break
                poses = r[0]
                Rr, tr = rel_pose(poses, gi, go)          # rod relative to barrel
                s_meas = tr @ u
                Rl, _ = rel_pose(poses, gg, gl)
                th_meas = prm["th0"] + np.radians(angle_about(Rl, zax))
                th_true = lever_angle(prm, prm["L0"] + s_meas)
                worst = max(worst, abs((np.degrees(th_meas - th_true) + 180) % 360 - 180))
                sgot = max(sgot, abs(s_meas))
        out["kin_err"], out["kin_unit"], out["turned_deg"] = worst, "deg", 360.0 if sgot > 25 else sgot
    elif truth["kind"] == "cam":
        # turn the cam a full turn each way; the follower's lift must follow e (sin(th0 + th) - sin th0)
        S = Sweeper(L, A, res, m, drv)
        prm = truth["params"]
        din = np.asarray([tj for tj in truth["joints"] if {tj["a"], tj["b"]} == {a_, b_}][0]["d_w"])
        u = np.asarray([tj for tj in truth["joints"] if tj["type"] == "P"][0]["d_w"])
        gf = g[truth["output"][1]]
        worst, turned = 0.0, 0.0
        for sgn in (+1, -1):
            poses = {q: (np.eye(3), np.zeros(3)) for q in m["groups"]}
            prev, acc = 0.0, 0.0
            for k in range(72):                          # 72 x 5 deg = one turn
                r = S.step(poses, sgn * np.radians(5.0))
                if r is None:
                    out["kin_fail"] = f"locked at {k} ({'+-'[sgn < 0]})"
                    break
                poses = r[0]
                th = angle_about(rel_pose(poses, gi, go)[0], din)
                acc += (th - prev + 180) % 360 - 180
                prev = th
                lift = rel_pose(poses, g[a_], gf)[1] @ u
                if "lift" in prm:                         # free outline: from the exact B-spline
                    want = prm["lift"](np.radians(acc))
                elif "rf" in prm:                         # roller: its centre rides on the offset circle
                    y_ = lambda ph: prm["e"] * np.sin(ph) + np.sqrt((prm["Rc"] + prm["rf"]) ** 2 - (prm["e"] * np.cos(ph)) ** 2)
                    want = y_(prm["th0"] + np.radians(acc)) - y_(prm["th0"])
                else:                                     # flat face: simple harmonic lift
                    want = prm["e"] * (np.sin(prm["th0"] + np.radians(acc)) - np.sin(prm["th0"]))
                worst = max(worst, abs(lift - want))
                turned = max(turned, abs(acc))
                if DEBUG:
                    print("cam", sgn, k, round(acc, 2), round(lift, 5), round(want, 5), round(lift - want, 5))
        out["kin_err"], out["kin_unit"], out["turned_deg"] = worst, "mm", turned
    elif truth["kind"] == "cylinder":
        # the whole assessment as the app runs it: the cylinder's record must give the travel window, name
        # where the stroke came from and say the slide is driven
        import assess
        with contextlib.redirect_stdout(io.StringIO()):
            recs = assess.assess(wd, log=lambda *a: None, workers=1)[0]
        prm = truth["params"]
        u = np.asarray(truth["joints"][0]["d_w"])
        rec = next((r_ for r_ in recs if set(r_.get("drv_groups", [])) == {gi, go}), None)
        if rec is None:
            out["kin_fail"] = "no record for the cylinder"
            return out
        k_ = float(np.asarray(rec["axis"]) @ u) * (1 if rec["drv_groups"][1] == go else -1)
        got = sorted([rec["minus"] * k_, rec["plus"] * k_])
        lo_t, hi_t = truth["limits"]
        out["limit_meas"], out["limit_true"] = [round(x, 2) for x in got], [round(lo_t, 2), round(hi_t, 2)]
        out["limit_err"] = max(abs(got[0] - lo_t), abs(got[1] - hi_t))
        out["tested"] = rec.get("tested")
        out["powered"] = (rec.get("drive") or {}).get("powered")
        out["src_ok"] = prm["src"] is None or prm["src"] in str(rec.get("tested"))
        out["power_ok"] = (not prm["power"]) or out["powered"] is True
        out["kin_err"], out["kin_unit"], out["turned_deg"] = 0.0, "mm", 360.0
    elif truth["kind"] == "screw":
        # turn the screw both ways; the carriage must travel lead x turns along the screw (either hand: the
        # thread is not modelled, so only the size of the ratio is checked, and it must not change sign)
        S = Sweeper(L, A, res, m, drv)
        prm = truth["params"]
        din = np.asarray([tj for tj in truth["joints"] if tj["type"] == "R"][0]["d_w"])
        gc = g[truth["output"][1]]
        worst, travel, signs = 0.0, 0.0, set()
        for sgn in (+1, -1):
            poses = {q: (np.eye(3), np.zeros(3)) for q in m["groups"]}
            prev, acc = 0.0, 0.0
            for k in range(36):                          # 36 x 30 deg = 3 turns each way
                r = S.step(poses, sgn * np.radians(30.0))
                if r is None:
                    out["kin_fail"] = f"locked at {k} ({'+-'[sgn < 0]})"
                    break
                poses = r[0]
                th = angle_about(rel_pose(poses, gi, go)[0], din)
                acc += (th - prev + 180) % 360 - 180
                prev = th
                x = rel_pose(poses, g[a_], gc)[1] @ din
                if abs(acc) > 1 and abs(x) > 1e-6:
                    signs.add(int(np.sign(x * acc)))
                worst = max(worst, abs(abs(x) - prm["lead"] * abs(acc) / 360.0))
                travel = max(travel, abs(x))
        if len(signs) > 1:
            worst = max(worst, 999.0)                    # the hand flipped mid-sweep
        out["kin_err"], out["kin_unit"], out["travel_mm"] = worst, "mm", travel
        out["turned_deg"] = 360.0 if travel > 0.5 * prm["lead"] else 0.0
    else:
        S = Sweeper(L, A, res, m, drv)
        rng_ = 180.0 if drv["kind"] == "R" else 200.0
        sw = S.sweep(1.0 if drv["kind"] == "R" else 1.0, rng_)
        din = np.asarray(truth["joints"][0]["d_w"]) if truth["kind"] == "limit_slide" else \
            np.asarray([tj for tj in truth["joints"] if {tj["a"], tj["b"]} == {a_, b_}][0]["d_w"])
        sgn = 1 if np.asarray(drv["d"]) @ din > 0 else -1
        # positive motion of 'b' relative to 'a' along/about truth axis
        drv_moves_b = (drv["g2"] == gi)       # rate is g2 relative to g1
        if drv["g1"] == gi:
            sgn = sgn
        else:
            sgn = -sgn
        lims = {k: sw[k]["limit"] * sgn for k in "+-" }
        lo_t, hi_t = truth["limits"]
        got = sorted(lims.values())
        out["limit_meas"] = got
        out["limit_true"] = [lo_t, hi_t]
        e = []
        if hi_t is not None:
            e.append(abs(got[1] - hi_t))
        if lo_t is not None:
            e.append(abs(got[0] - lo_t))
        out["limit_err"] = max(e)
        out["limit_reason"] = [sw[k]["reason"] for k in "+-"]
    return out


if __name__ == "__main__":
    fams = sys.argv[1].split(",") if len(sys.argv) > 1 else list(FAMILIES)
    seeds = range(int(sys.argv[2]) if len(sys.argv) > 2 else 2)
    results = []
    for fam in fams:
        modes = {"slider_stop": ["-"], "lead_screw": ["integrated", "separate"],
                 "cylinder": ["rod", "rod_plain", "guided", "slide"]}.get(fam, ["integrated", "separate", "missing"])
        # a lead screw is only known by its name (an anonymous one is a plain shaft and the table a free slide)
        for names in (("named",) if fam == "lead_screw" else ("named", "anon")):
            for mode in modes:
                for c in (0.0, 0.1):
                    for s in seeds:
                        t0 = time.time()
                        try:
                            r = run_case(fam, s, names, mode, c)
                        except Exception as ex:
                            r = {"case": f"{fam}_{names}_{mode}_c{c}_s{s}", "family": fam, "names": names, "mode": mode,
                                 "c": c, "error": repr(ex)[:200]}
                            traceback.print_exc()
                        r["time"] = round(time.time() - t0, 1)
                        results.append(r)
                        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()},
                                         ensure_ascii=False), flush=True)
    json.dump(results, open(f"{ROOT}/results_{'_'.join(fams)}.json", "w"), ensure_ascii=False, indent=1, default=float)

"""Run the app's whole job (parse, contacts, recognition, sweeps, work cycles, line flow, viewer files) on one
STEP file without the window, exactly as app.run_job does it.

    python run_pipeline.py model.step jobs_dir label

KINESIM_NATIVE=0 / 1 picks the Python or the Rust core.  Each run needs its own jobs_dir: the app reuses
results of earlier jobs on the same file it finds there."""
import os
import sys
import time
import json
import shutil

if __name__ == "__main__":
    step, jobs, label = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(jobs, exist_ok=True)
    os.environ["KINESIM_JOBS"] = jobs
    os.environ.setdefault("KINESIM_GPU", "0")
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    import app
    try:
        import native
        nat = "on" if native.core is not None else "off (" + native.why + ")"
    except ImportError:
        nat = "none (code without the Rust core)"
    jid = label
    wd = os.path.join(jobs, jid)
    shutil.rmtree(wd, ignore_errors=True)
    os.makedirs(wd)
    shutil.copy(step, os.path.join(wd, "input.step"))
    app._write_json(os.path.join(wd, "status.json"),
                    {"name": os.path.basename(step), "stage": "排隊中", "log": [], "pct": 0, "params": {}})
    t0 = time.time()
    app.run_job(jid)
    dt = time.time() - t0
    st = json.load(open(os.path.join(wd, "status.json"), encoding="utf-8"))
    stages = [ln for ln in st["log"] if "▶" in ln]
    print(f"{label}: native={nat} total {dt:.1f}s "
          f"final stage {st['stage']}")
    for ln in stages:
        print("  " + ln)

"""Compare every result file of two job folders (one run with the Python core, one with the Rust core).

    python compare_jobs.py job_a job_b

Pickles are compared field by field (floats exactly), JSON likewise, binary files byte for byte.  Left
out: run-time fields (durations, clock times) and the log text with its time stamps."""
import os
import sys
import json
import pickle
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

TIME_KEYS = {"sweep_s", "t0", "now", "eta", "log", "t", "elapsed", "secs", "time"}
SKIP_FILES = {"input.step"}


def diff(a, b, path, out, depth=0):
    if len(out) > 60:
        return
    if depth > 40:
        return
    if isinstance(a, dict) and isinstance(b, dict):
        ka, kb = set(a), set(b)
        for k in sorted(ka | kb, key=str):
            if k in TIME_KEYS:
                continue
            if k not in ka or k not in kb:
                out.append(f"{path}[{k!r}]: only in {'b' if k not in ka else 'a'}")
                continue
            diff(a[k], b[k], f"{path}[{k!r}]", out, depth + 1)
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", out, depth + 1)
    elif isinstance(a, (set, frozenset)) and isinstance(b, (set, frozenset)):
        if a != b:
            out.append(f"{path}: sets differ ({len(a ^ b)} elements)")
    elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a_, b_ = np.asarray(a), np.asarray(b)
        if a_.dtype == object or b_.dtype == object:
            diff(a_.tolist(), b_.tolist(), path, out, depth + 1)
        elif a_.shape != b_.shape or a_.dtype != b_.dtype:
            out.append(f"{path}: array {a_.shape}/{a_.dtype} vs {b_.shape}/{b_.dtype}")
        elif not np.array_equal(a_, b_, equal_nan=a_.dtype.kind in "fc"):
            nd = int(np.sum(a_ != b_)) if a_.dtype.kind not in "fc" else int(np.sum(~((a_ == b_) | (np.isnan(a_) & np.isnan(b_)))))
            md = float(np.nanmax(np.abs(a_ - b_))) if a_.dtype.kind in "fc" else 0.0
            out.append(f"{path}: arrays differ in {nd} of {a_.size} (max {md:.3g})")
    elif isinstance(a, float) and isinstance(b, float):
        if not (a == b or (a != a and b != b)):
            out.append(f"{path}: {a!r} != {b!r}")
    elif hasattr(a, "__dict__") and hasattr(b, "__dict__") and type(a) is type(b):
        diff({k: v for k, v in vars(a).items() if not callable(v)}, {k: v for k, v in vars(b).items() if not callable(v)},
             path + "." + type(a).__name__, out, depth + 1)
    else:
        try:
            same = a == b
            if isinstance(same, np.ndarray):
                same = same.all()
        except Exception:
            same = False
        if not same:
            out.append(f"{path}: {str(a)[:70]!r} != {str(b)[:70]!r}")


def files(d):
    for root, _, fs in os.walk(d):
        for f in fs:
            p = os.path.relpath(os.path.join(root, f), d)
            if f not in SKIP_FILES:
                yield p.replace("\\", "/")


def compare(a, b):
    report = {}
    fa, fb = set(files(a)), set(files(b))
    for f in sorted(fa ^ fb):
        report[f] = [f"only in {'a' if f in fa else 'b'}"]
    for f in sorted(fa & fb):
        pa, pb = os.path.join(a, f), os.path.join(b, f)
        out = []
        if f.endswith(".pkl"):
            diff(pickle.load(open(pa, "rb")), pickle.load(open(pb, "rb")), "", out)
        elif f.endswith(".json"):
            diff(json.load(open(pa, encoding="utf-8")), json.load(open(pb, encoding="utf-8")), "", out)
        else:
            if open(pa, "rb").read() != open(pb, "rb").read():
                out.append("bytes differ")
        if out:
            report[f] = out
    return report, sorted(fa & fb)


if __name__ == "__main__":
    rep, common = compare(sys.argv[1], sys.argv[2])
    print(f"files compared: {len(common)}")
    for f, out in rep.items():
        print(f"  {f}:")
        for ln in out[:12]:
            print("      " + ln)
    print("IDENTICAL" if not rep else f"FILES WITH DIFFERENCES: {len(rep)}")
    sys.exit(1 if rep else 0)

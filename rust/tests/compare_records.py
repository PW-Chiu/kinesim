"""Deep comparison of two assessment results (assessment record lists, pickled).

    python compare_records.py a.pkl b.pkl

Every field must be equal; floats exactly (the Rust core computes the same bits).  Only run-time fields
(how long a sweep took) are left out."""
import sys
import pickle
import numpy as np

SKIP = {"sweep_s"}


def diff(a, b, path, out):
    if len(out) > 40:
        return
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k in SKIP:
                continue
            if k not in a or k not in b:
                out.append(f"{path}.{k}: only in {'b' if k not in a else 'a'}")
                continue
            diff(a[k], b[k], f"{path}.{k}", out)
    elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            out.append(f"{path}: length {len(a)} != {len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f"{path}[{i}]", out)
    elif isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        a_, b_ = np.asarray(a), np.asarray(b)
        if a_.shape != b_.shape or not np.array_equal(a_, b_, equal_nan=a_.dtype.kind == "f"):
            out.append(f"{path}: arrays differ {a_.shape} {b_.shape}")
    elif isinstance(a, float) and isinstance(b, float):
        if not (a == b or (a != a and b != b)):
            out.append(f"{path}: {a!r} != {b!r}")
    elif a != b:
        out.append(f"{path}: {str(a)[:80]!r} != {str(b)[:80]!r}")


def compare(ra, rb):
    out = []
    if len(ra) != len(rb):
        out.append(f"record count {len(ra)} != {len(rb)}")
    for i, (x, y) in enumerate(zip(ra, rb)):
        diff(x, y, f"rec[{i}]", out)
    return out


if __name__ == "__main__":
    ra = pickle.load(open(sys.argv[1], "rb"))
    rb = pickle.load(open(sys.argv[2], "rb"))
    out = compare(ra, rb)
    print(f"records: {len(ra)} vs {len(rb)}")
    for line in out[:40]:
        print("  " + line)
    print("IDENTICAL" if not out else f"DIFFERENCES: {len(out)}{'+' if len(out) > 40 else ''}")
    sys.exit(1 if out else 0)

"""Time the sweeps of chosen mechanisms of one analysed job (one core, no GPU) and compare their records
with a reference result file.

    python sweep_bench.py job_dir reference_records.pkl 11,1

KS_DEV=folder puts a development build of ks_core first on the path."""
import os
import sys
import time
import pickle

os.environ["KINESIM_GPU"] = "0"
if os.environ.get("KS_DEV"):
    sys.path.insert(0, os.environ["KS_DEV"])
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(1, os.path.join(HERE, "..", ".."))
sys.path.insert(2, HERE)

if __name__ == "__main__":
    wd, ref, only = sys.argv[1], sys.argv[2], {int(x) for x in sys.argv[3].split(",")}
    import native
    import assess
    from compare_records import compare
    t = time.time()
    recs, _, _ = assess.assess(wd, log=lambda *a: None, only=only, workers=1)
    dt = time.time() - t
    want = [r for r in pickle.load(open(ref, "rb")) if r.get("mech") in only]
    got = [r for r in recs if r.get("mech") in only]
    out = compare(want, got)
    print(f"native={'on' if native.core else 'off'} mechanisms {sorted(only)}: {dt:.1f}s, {len(got)} records, "
          + ("IDENTICAL" if not out else f"DIFFERENT ({len(out)})"))
    for ln in out[:10]:
        print("  " + ln)

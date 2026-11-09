"""usage: python score_dir.py FITS_DIR  (files tag__dataset.json; truths in dev/task-404404/val/<dataset>/truth.json)"""
import glob, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score import errors
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*__*.json"))):
    tag, ds = os.path.basename(f)[:-5].split("__")
    if os.path.getsize(f) == 0:
        continue                                  # still running (the control scripts open their output first)
    tdir = "dev/task-404404/shipped" if ds.startswith(("hidden_", "dev_")) else "dev/task-404404/val"
    e = errors(json.load(open(f)), json.load(open(f"{tdir}/{ds}/truth.json")))
    print(f"{tag:4s} {ds:22s} dA={e['dA']:.4f} drho={e['drho']:+.4f} df={e['df']:.4f} dV={e['dV']:+.1%}")

"""Errors of fits/<method>/<name>.json against pilot/<name>/truth.json (or a given data root)."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evalfits import errors
root = sys.argv[1]
for m in sys.argv[2:]:
    rows = []
    for f in sorted(glob.glob(f"fits/{m}/*.json")):
        n = os.path.basename(f)[:-5]
        tp = os.path.join(root, n, "truth.json")
        if not os.path.exists(tp): continue
        a = json.load(open(f)); e = errors(a, json.load(open(tp))); rows.append(e)
        print(f"{m:8s} {n:10s} A {e['A']:.3f} rho {e['rho']:+.3f} f {e['f']:.3f} q {e['q']:.3f} ({a.get('secs',0):.0f}s)")

"""Diagnostic round 2: can the data make beta better identified? Variants of a specification, fitted by the
reference. short: c x 0.4 (2-6.4 s) and gamma + 0.3; lowbg: spontaneous peak x 0.6 and A x 1.3.
usage: python variant2.py SPEC OFFSET VARIANT"""
import copy
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tasks" / "task-393445" / "tests"))
sys.path.insert(0, str(ROOT / "tasks" / "task-393445" / "solution"))
import estimate as e  # noqa: E402
import generate_data as g  # noqa: E402

name, off, v = sys.argv[1], int(sys.argv[2]), sys.argv[3]
spec = copy.deepcopy(g.SPECS[name])
if v == "short":
    spec["c"] = [max(2.0, 0.4 * c) for c in spec["c"]]
    spec["gam"] = [min(1.5, x + 0.3) for x in spec["gam"]]
elif v == "lowbg":
    spec["peak"] = [0.6 * p for p in spec["peak"]]
    spec["A"] = [[1.3 * a for a in row] for row in spec["A"]]
g.SPECS["variant"] = spec
out = Path(os.environ["VAR_DATA"]) / f"{name.replace('/', '_')}_{v}_k{off}"
rec = g.one("variant", out, off)
f = e.run(str(out))
print(f"{name} k{off} {v}: beta {f['beta']:.3f} / {spec['beta']:.2f} ({f['beta'] - spec['beta']:+.3f})  "
      f"V {f['V']:.3f} / {rec['salience_variance']:.3f}  calls {rec['n_calls']}  {f['seconds']:.0f}s", flush=True)

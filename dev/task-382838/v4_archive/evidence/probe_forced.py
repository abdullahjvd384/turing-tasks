"""Reference restricted to a fixed position structure (k days per side) on a real hidden file: what a
solver that hard-codes 'no interior effects' scores."""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("ref", ROOT / "tasks/task-382838/solution/estimate.py")
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
truth = json.loads((ROOT / "tasks/task-382838/tests/data/ground_truth.json").read_text())
ds, ks = sys.argv[1], [int(k) for k in sys.argv[2:]]
base = ROOT / f"tasks/task-382838/tests/data/{ds}"
st = json.loads((base / "hidden_store.json").read_text())
raw = np.loadtxt(base / "hidden_reports.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
for k in ks:
    R.CANDIDATES = (tuple(range(k)) + tuple(range(R.SPAN, R.SPAN + k)),)
    d = R.ReportList(raw[:, 1], raw[:, 2], raw[:, 3], st["data_cutoff_day"])
    med, q = R.fit(d, st["last_dispatch_day"])
    print(f"{ds} forced k={k}: median {med - truth[ds]['median']:+.3f} q95 {q - truth[ds]['q95']:+.3f}", flush=True)

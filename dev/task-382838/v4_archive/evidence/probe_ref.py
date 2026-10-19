"""New reference (k = 0,1,2,3,5) on given real hidden report files: errors, chosen structure, time."""
import importlib.util, json, shutil, sys, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("ref", ROOT / "tasks/task-382838/solution/estimate.py")
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
import numpy as np
truth = json.loads((ROOT / "tasks/task-382838/tests/data/ground_truth.json").read_text())
for ds in sys.argv[1:]:
    base = ROOT / f"tasks/task-382838/tests/data/{ds}"
    st = json.loads((base / "hidden_store.json").read_text())
    raw = np.loadtxt(base / "hidden_reports.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    t0 = time.time(); d = R.ReportList(raw[:, 1], raw[:, 2], raw[:, 3], st["data_cutoff_day"])
    med, q = R.fit(d, st["last_dispatch_day"])
    print(f"{ds}: median {med - truth[ds]['median']:+.3f} q95 {q - truth[ds]['q95']:+.3f} selected {R.selected} {time.time() - t0:.0f}s", flush=True)

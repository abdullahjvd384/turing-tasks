"""Per-hidden-file errors of exp_sieve and three_positions on the real hidden report files."""
import importlib.util, json, shutil, sys, tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("oracle_core", ROOT / "tasks/task-382838/solution/estimate.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); sys.modules["oracle_core"] = m
import controls as C
truth = json.loads((ROOT / "tasks/task-382838/tests/data/ground_truth.json").read_text())
for ds in sorted(truth):
    with tempfile.TemporaryDirectory() as td:
        for n in ("reports.csv", "store.json"):
            shutil.copy(ROOT / f"tasks/task-382838/tests/data/{ds}/hidden_{n}", Path(td) / n)
        for k in sys.argv[1:]:
            med, q = C.METHODS[k](td)
            print(f"{ds} {k:16s} median {med - truth[ds]['median']:+.3f}  q95 {q - truth[ds]['q95']:+.3f}", flush=True)

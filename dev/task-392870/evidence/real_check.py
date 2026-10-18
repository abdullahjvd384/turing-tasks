"""Fit selected estimators on the real hidden files of #392870 (local, outside the verifier image).
usage: python real_check.py <method> [hidden_k ...]"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import calibrate  # noqa: E402

calibrate.oracle_module()
import controls as C  # noqa: E402

TASK = HERE.parents[2] / "tasks/task-392870/tests/data"
gt = json.loads((TASK / "ground_truth.json").read_text())
method = sys.argv[1]
names = sys.argv[2:] or sorted(gt)
for name in names:
    src = TASK / name
    import shutil, tempfile
    with tempfile.TemporaryDirectory() as td:
        shutil.copy(src / f"hidden_tickets.csv", Path(td) / "tickets.csv")
        shutil.copy(src / f"hidden_network.json", Path(td) / "network.json")
        med, q = C._reference(td) if method == "oracle" else C.METHODS[method](td)
    t = gt[name]
    print(f"{method} {name} {med - t['median']:+.3f} / {q - t['q95']:+.3f}", flush=True)

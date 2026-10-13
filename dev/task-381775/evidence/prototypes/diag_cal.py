"""Re-fit one calibration replicate with the reference and print the whole search record.
Usage: python diag_cal.py SPEC REP
"""
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "dev/task-381775/provenance"))
import generate_data as GD  # noqa: E402

name, rep = sys.argv[1], int(sys.argv[2])
spec = importlib.util.spec_from_file_location("oracle_core", ROOT / "tasks/task-381775/solution/estimate.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
seed = 9_000_000 + 1000 * list(GD.SPECS).index(name) + rep
y, s = GD.simulate(GD.SPECS[name], seed)
est, rec = m.estimate(y, s)
print(name, rep, "err %+.4f" % (est - GD.truth(GD.SPECS[name])["mean_effect"]))
print(json.dumps(rec, indent=1))

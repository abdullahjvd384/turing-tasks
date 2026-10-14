"""Run a blind-trial program with --verbose on one fresh replicate of a candidate spec, to see what
structure its search chose (stderr is saved). Same seeds as trial_regrade.py.

usage: python diag_lever.py <specs module or -> <spec> <rep> <program estimate.py> [extra args]
"""
import importlib
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "provenance"))
sys.path.insert(0, str(HERE.parent))
import generate_data as GD  # noqa: E402

TRIAL_PY = "C:/Users/abdul/selpub_trials/venv/Scripts/python.exe"

mod, name, rep, prog = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
if mod != "-":
    GD.SPECS.update(importlib.import_module(mod).SPECS)
seed = 9_500_000 + 1000 * list(GD.SPECS).index(name) + rep
TMP_ROOT = HERE.parents[3] / ".calib_tmp" / "regrade_tmp"    # %TEMP% is wiped periodically here
TMP_ROOT.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(dir=TMP_ROOT) as td:
    GD.write_dataset(Path(td), GD.SPECS[name], seed)
    out = Path(td) / "out.json"
    log = HERE / "logs" / f"diag_{name}_rep{rep}_{Path(prog).parent.parent.name}.log"
    t0 = time.time()
    with open(log, "w", encoding="utf-8") as fh:
        subprocess.run([TRIAL_PY, prog, "--data-dir", td, "--output", str(out)] + sys.argv[5:],
                       stdout=subprocess.DEVNULL, stderr=fh, timeout=900,
                       env={"PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "1", "SYSTEMROOT": "C:/Windows", "PATH": ""})
    est = out.read_text() if out.exists() else "NO OUTPUT"
    print(name, rep, "seed", seed, "truth %.4f" % GD.truth(GD.SPECS[name])["mean_effect"], "out", est.strip(),
          "%.0fs" % (time.time() - t0), "log", log)

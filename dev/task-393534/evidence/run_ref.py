"""Run an estimator on dev and hidden datasets (hidden files handed over under the documented names).
usage: python run_ref.py <estimate.py> <out.jsonl> name [name ...]"""
import json, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path
TASK = Path(__file__).resolve().parents[3] / "tasks" / "task-393534"
est, out = sys.argv[1], sys.argv[2]
truth = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())
for name in sys.argv[3:]:
    d = Path(tempfile.mkdtemp(prefix="smf_"))
    if name.startswith("hidden_"):
        for f in ("photons.csv", "molecules.csv"):
            shutil.copy(TASK / "tests" / "data" / name / f"hidden_{f}", d / f)
    else:
        for f in ("photons.csv", "molecules.csv"):
            shutil.copy(TASK / "environment" / "data" / name / f, d / f)
    t0 = time.time()
    p = subprocess.run([sys.executable, est, "--data-dir", str(d), "--output", str(d / "o.json")],
                       capture_output=True, text=True)
    rec = {"name": name, "sec": round(time.time() - t0, 1), "rc": p.returncode}
    if p.returncode == 0:
        rec.update(json.loads((d / "o.json").read_text()))
        if name in truth:
            import math
            rec["err"] = {k: round(math.log(rec[k] / truth[name][k]), 4) for k in ("k_HL", "k_LH")}
    else:
        rec["stderr"] = p.stderr[-800:]
    print(json.dumps(rec), flush=True)
    with open(out, "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    shutil.rmtree(d, ignore_errors=True)

"""Reference and the roster models' #392871 estimators (stand-ins, renamed input format) on the six v6 hidden report
files, without the time limit. usage: python real_runs_v6.py <method> [...] [--files hidden_1,...]
methods: reference | gpt392871 | opus392871"""
import json, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-382838"
DATA = TASK / "tests" / "data"
GT = json.loads((DATA / "ground_truth.json").read_text())
COLS = {"report_id": "claim_id", "intake": "check_in", "dispatch": "check_out", "spoilage": "failure", "report": "claim"}


def one(job):
    method, name = job
    with tempfile.TemporaryDirectory() as td:
        dd = Path(td) / "d"; dd.mkdir()
        if method == "reference":
            prog = TASK / "solution" / "estimate.py"
            for f in ("reports.csv", "store.json"):
                shutil.copy(DATA / name / f"hidden_{f}", dd / f)
        else:
            prog = HERE / "proxy_models" / method / "estimate.py"
            pd.read_csv(DATA / name / "hidden_reports.csv").rename(columns=COLS).to_csv(dd / "claims.csv", index=False)
            st = json.loads((DATA / name / "hidden_store.json").read_text())
            (dd / "portal.json").write_text(json.dumps({"portal_start_day": st["first_report_day"],
                                                        "export_day": st["data_cutoff_day"],
                                                        "last_checkout_day": st["last_dispatch_day"]}))
        t0 = time.time()
        r = subprocess.run([sys.executable, str(prog), "--data-dir", str(dd), "--output", str(Path(td) / "o.json")],
                           stdin=subprocess.DEVNULL, capture_output=True, text=True)
        if r.returncode:
            return f"{method:11s} {name}: FAILED {r.stderr[-200:]}"
        o = json.loads((Path(td) / "o.json").read_text())
    t = GT[name]
    return f"{method:11s} {name}: median {o['median'] - t['median']:+.3f}  q95 {o['q95'] - t['q95']:+.3f}  ({time.time() - t0:.0f} s)"


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--files")]
    files = next((a.split("=", 1)[1].split(",") for a in sys.argv[1:] if a.startswith("--files=")), sorted(GT))
    jobs = [(m, n) for m in args for n in files]
    with ThreadPoolExecutor(3) as ex:
        for line in ex.map(one, jobs):
            print(line, flush=True)

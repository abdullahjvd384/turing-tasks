"""Run the pass5 models' #392871 estimators (stand-ins: same task family, written by GPT-6 max and Opus 5.5 low)
on #382828 claim-format data. The #382828 files are renamed to #392871's format (reports.csv -> claims.csv,
columns plant_id/arrival/dispatch/symptom/report -> claim_id/check_in/check_out/failure/claim, surveillance.json
keys -> portal.json keys), so the models' code runs unchanged.
usage: python run_proxies.py <data_root> <ground_truth.json> <file_prefix> <model> [<model> ...]
       e.g. run_proxies.py ../../../../tasks/task-382828/tests/data ../../../../tasks/task-382828/tests/data/ground_truth.json hidden_ gpt392871 opus392871
       (<data_root>/<name>/<prefix>reports.csv and <prefix>surveillance.json for every name in the truth file)"""
import json, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
COLS = {"plant_id": "claim_id", "arrival": "check_in", "dispatch": "check_out", "symptom": "failure", "report": "claim"}
KEYS = {"surveillance_start_day": "portal_start_day", "export_day": "export_day", "last_dispatch_day": "last_checkout_day"}


def one(job):
    model, root, name, prefix, truth = job
    with tempfile.TemporaryDirectory() as td:
        dd = Path(td) / "d"; dd.mkdir()
        pd.read_csv(root / name / f"{prefix}reports.csv").rename(columns=COLS).to_csv(dd / "claims.csv", index=False)
        s = json.loads((root / name / f"{prefix}surveillance.json").read_text())
        (dd / "portal.json").write_text(json.dumps({KEYS[k]: v for k, v in s.items() if k in KEYS}))
        out = Path(td) / "o.json"
        t0 = time.time()
        r = subprocess.run([sys.executable, str(HERE / model / "estimate.py"), "--data-dir", str(dd), "--output", str(out)],
                           cwd=td, stdin=subprocess.DEVNULL, capture_output=True, text=True)
        if r.returncode or not out.exists():
            return f"{model:11s} {name}: FAILED exit {r.returncode} {r.stderr[-200:]}"
        o = json.loads(out.read_text())
        return (f"{model:11s} {name}: median {o['median'] - truth['median']:+.3f}  q95 {o['q95'] - truth['q95']:+.3f}"
                f"  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    root, gt, prefix = Path(sys.argv[1]).resolve(), json.loads(Path(sys.argv[2]).read_text()), sys.argv[3]
    jobs = [(m, root, n, prefix, gt[n]) for m in sys.argv[4:] for n in sorted(gt)]
    with ThreadPoolExecutor(3) as ex:
        for line in ex.map(one, jobs):
            print(line, flush=True)

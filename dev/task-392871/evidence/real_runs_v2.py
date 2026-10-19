"""Reference and the roster models' own estimators (stand-ins, v1 pass5 code) on the six v2 hidden claim files,
without the time limit. usage: python real_runs_v2.py <method> [...]   (reference | gpt392871 | opus392871)"""
import json, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-392871"
DATA = TASK / "tests" / "data"
GT = json.loads((DATA / "ground_truth.json").read_text())


def one(job):
    method, name = job
    prog = TASK / "solution" / "estimate.py" if method == "reference" else HERE / "proxy_models" / method / "estimate.py"
    with tempfile.TemporaryDirectory() as td:
        dd = Path(td) / "d"; dd.mkdir()
        for f in ("claims.csv", "portal.json", "network.json"):
            shutil.copy(DATA / name / f"hidden_{f}", dd / f)
        t0 = time.time()
        r = subprocess.run([sys.executable, str(prog), "--data-dir", str(dd), "--output", str(Path(td) / "o.json")],
                           stdin=subprocess.DEVNULL, capture_output=True, text=True)
        if r.returncode:
            return f"{method:11s} {name}: FAILED {r.stderr[-200:]}"
        o = json.loads((Path(td) / "o.json").read_text())
    t = GT[name]
    return f"{method:11s} {name}: median {o['median'] - t['median']:+.3f}  q95 {o['q95'] - t['q95']:+.3f}  ({time.time() - t0:.0f} s)"


if __name__ == "__main__":
    jobs = [(m, n) for m in sys.argv[1:] for n in sorted(GT)]
    with ThreadPoolExecutor(2) as ex:
        for line in ex.map(one, jobs):
            print(line, flush=True)

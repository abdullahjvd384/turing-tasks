"""Errors of the reference solution on the six real hidden report files (no time limit), v2 data.
usage: python probe_real_v2.py   (writes logs/probe_real_v2.log)"""
import json, shutil, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-382828"
DATA = TASK / "tests" / "data"
GT = json.loads((DATA / "ground_truth.json").read_text())
out = []
for name in sorted(GT):
    with tempfile.TemporaryDirectory() as td:
        dd = Path(td) / "d"; dd.mkdir()
        for f in ("reports.csv", "surveillance.json", "nursery.json"):
            shutil.copy(DATA / name / f"hidden_{f}", dd / f)
        t0 = time.time()
        subprocess.run([sys.executable, str(TASK / "solution" / "estimate.py"), "--data-dir", str(dd),
                        "--output", str(Path(td) / "o.json")], check=True, stdin=subprocess.DEVNULL)
        o = json.loads((Path(td) / "o.json").read_text())
    t = GT[name]
    out.append(f"reference {name}: median {o['median'] - t['median']:+.3f}  q95 {o['q95'] - t['q95']:+.3f}  ({time.time() - t0:.0f} s)")
    print(out[-1], flush=True)
(HERE / "logs" / "probe_real_v2.log").write_text("\n".join(out) + "\n", encoding="utf-8")

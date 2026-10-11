"""Grade an estimator dir on the hidden surveys: python grade.py <estimator.py> <python> <out.json> [tol_zp tol_slope]"""
import json, os, shutil, subprocess, sys, tempfile, time
from pathlib import Path
TASK = Path("C:/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-382828")
est, py, outp = sys.argv[1], sys.argv[2], sys.argv[3]
tz = float(sys.argv[4]) if len(sys.argv) > 4 else 0.03; ts = float(sys.argv[5]) if len(sys.argv) > 5 else 0.20
truth = json.loads((TASK / "tests/data/ground_truth.json").read_text())
res = {}
for s in sorted(truth):
    work = Path(tempfile.mkdtemp(prefix="tfg_")); d = work / "data"; d.mkdir()
    for n in ("galaxies.csv", "survey.json"):
        shutil.copyfile(TASK / "tests/data" / s / f"hidden_{n}", d / n)
    t = time.time()
    try:
        p = subprocess.run([py, est, "--data-dir", str(d), "--output", str(work / "o.json")], cwd=work,
                           capture_output=True, text=True, timeout=1200)
        o = json.loads((work / "o.json").read_text())
        ez = o["zero_point"] - truth[s]["zero_point"]; es = o["slope"] - truth[s]["slope"]
        res[s] = dict(zero_point=o["zero_point"], slope=o["slope"], err_zp=ez, err_slope=es,
                      pass_zp=abs(ez) <= tz, pass_slope=abs(es) <= ts, sec=round(time.time() - t))
    except Exception as e:
        res[s] = dict(error=repr(e)[:300], sec=round(time.time() - t))
    print(s, res[s], flush=True)
    shutil.rmtree(work, ignore_errors=True)
ok = all(r.get("pass_zp") and r.get("pass_slope") for r in res.values())
print("REWARD", int(ok), flush=True)
Path(outp).write_text(json.dumps(res, indent=1))

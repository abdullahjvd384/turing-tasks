"""Grade an estimator program on the hidden surveys outside Docker, with the errors of every
scored quantity. The official verdict comes from the real verifier image
(run_controls.py <task_dir> <label>=<estimator dir>); this script shows the detail.

usage: python grade_trial.py <estimate.py> <python> <out.json> [tol_zp tol_slope tol_q1 tol_q2 tol_q3]
Default tolerances: the constants of tests/test_state.py. The run limit is 600 s as in the
verifier; a slower run is recorded as a failure with its time.
"""
import json, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path

TASK = Path(__file__).resolve().parents[4] / "tasks" / "task-382828"
est, py, outp = sys.argv[1], sys.argv[2], sys.argv[3]
src = (TASK / "tests" / "test_state.py").read_text(encoding="utf-8")
const = {k: float(re.search(rf"^{k} = ([0-9.]+)", src, re.M).group(1)) for k in ("TOL_ZP", "TOL_SLOPE", "CALL_TIMEOUT_SEC")}
const["TOL_Q"] = [float(x) for x in re.search(r"^TOL_Q = \(([^)]*)\)", src, re.M).group(1).split(",")]
if len(sys.argv) > 8:
    tz, ts, tq = float(sys.argv[4]), float(sys.argv[5]), [float(x) for x in sys.argv[6:9]]
else:
    tz, ts, tq = const["TOL_ZP"], const["TOL_SLOPE"], const["TOL_Q"]
limit = const["CALL_TIMEOUT_SEC"]
truth = json.loads((TASK / "tests/data/ground_truth.json").read_text())


def is_num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


res = {}
for s in sorted(truth):
    work = Path(tempfile.mkdtemp(prefix="tfg_")); d = work / "data"; d.mkdir()
    for n in ("galaxies.csv", "survey.json"):
        shutil.copyfile(TASK / "tests/data" / s / f"hidden_{n}", d / n)
    t = time.time()
    try:
        p = subprocess.run([py, est, "--data-dir", str(d), "--output", str(work / "o.json")], cwd=work,
                           capture_output=True, text=True, timeout=limit)
        sec = round(time.time() - t)
        o = json.loads((work / "o.json").read_text())
        q = o.get("scatter_quantiles")
        contract = (isinstance(o, dict) and set(o) == {"zero_point", "slope", "scatter_quantiles"}
                    and is_num(o["zero_point"]) and is_num(o["slope"]) and isinstance(q, list) and len(q) == len(truth[s]["scatter_quantiles"])
                    and all(isinstance(r, list) and len(r) == 2 and all(is_num(x) for x in r) for r in q))
        if not contract:
            res[s] = dict(error="output contract violated", output=repr(o)[:300], sec=sec)
        else:
            ez = o["zero_point"] - truth[s]["zero_point"]; es = o["slope"] - truth[s]["slope"]
            eq = [[q[i][j] - truth[s]["scatter_quantiles"][i][j] for j in range(2)] for i in range(len(q))]
            mq = max(abs(e) for r in eq for e in r)
            res[s] = dict(zero_point=o["zero_point"], slope=o["slope"], scatter_quantiles=q, err_zp=ez, err_slope=es,
                          err_q=eq, max_err_q=mq, pass_zp=abs(ez) <= tz, pass_slope=abs(es) <= ts, pass_q=all(abs(e) <= tq[i] for i, r in enumerate(eq) for e in r), sec=sec)
    except subprocess.TimeoutExpired:
        res[s] = dict(error=f"timed out after {limit:.0f} s", sec=round(time.time() - t))
    except Exception as e:
        res[s] = dict(error=repr(e)[:300], sec=round(time.time() - t))
    print(s, res[s], flush=True)
    shutil.rmtree(work, ignore_errors=True)
ok = all(r.get("pass_zp") and r.get("pass_slope") and r.get("pass_q") for r in res.values())
print("REWARD", int(ok), f"(tolerances {tz} / {ts} / {tq})", flush=True)
Path(outp).write_text(json.dumps(dict(tolerances=dict(zero_point=tz, slope=ts, scatter_quantiles=tq), reward=int(ok), surveys=res), indent=1) + "\n")

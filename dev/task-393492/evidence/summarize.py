"""Tolerance rule + calibration table + oracle answers (dev only).

Tolerance rule (per quantity k, then grouped: TOL_Q = max over q12, q21, q32; TOL_Q23 = q23):
  tol_k = smallest multiple of 0.01 that is at least
          max( 1.25 x worst |ln(est/truth)| of the two correct estimators over every calibration fit,
               max over the six shipped hidden files of |ln(q_hat/q)| + sqrt(6) se_k )
  The second term is the quadratic (observed-information) form of the identifiability requirement: on every
  shipped file, the profile log-likelihood at ln(truth) +/- tol must be >= 3.0 units below the maximum
  (checked directly afterwards by profile.py).
"""
import glob
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-393492"
KEYS = ("q12", "q21", "q23", "q32")

se = {}
for f in sorted(glob.glob(str(HERE / "se_scan_hidden_*.jsonl"))):
    for line in open(f):
        r = json.loads(line)
        se[r["dataset"]] = r
cal = [json.loads(l) for l in open(HERE / "calibration_runs.jsonl")] if (HERE / "calibration_runs.jsonl").exists() else []
truth = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())

rows = []
for ds, r in sorted(se.items()):
    rows.append(dict(dataset=ds, replicate=0, estimator="reference", abs_log_err={k: abs(r[k]["err"]) for k in KEYS}))
rows += cal

worst = {k: max(r["abs_log_err"][k] for r in rows) for k in KEYS}
ident = {k: max(se[ds][k]["tol_needed"] for ds in se) for k in KEYS}
need = {k: max(1.25 * worst[k], ident[k]) for k in KEYS}
ceil = lambda x: math.ceil(x * 100 - 1e-9) / 100
tol_q = ceil(max(need[k] for k in ("q12", "q21", "q32")))
tol_23 = ceil(need["q23"])

lines = [f"fits: {len(rows)} ({sum(r['estimator'] == 'reference' for r in rows)} reference, "
         f"{sum(r['estimator'] == 'comparator' for r in rows)} comparator); shipped-file SE rows: {len(se)}", ""]
lines.append("quantity | worst |ln| (all correct fits) | 1.25 x worst | max_file(|err| + sqrt(6) se) | need")
for k in KEYS:
    lines.append(f"{k} | {worst[k]:.4f} | {1.25 * worst[k]:.4f} | {ident[k]:.4f} | {need[k]:.4f}")
lines += ["", f"TOL_Q (q12, q21, q32) = {tol_q:.2f}   TOL_Q23 = {tol_23:.2f}", ""]
lines.append("per fit: dataset replicate estimator | |ln| q12 q21 q23 q32")
for r in sorted(rows, key=lambda r: (r["dataset"], r["estimator"], r["replicate"])):
    e = r["abs_log_err"]
    lines.append(f"{r['dataset']} r{r['replicate']} {r['estimator']:10s} | " + " ".join(f"{e[k]:.3f}" for k in KEYS))
lines += ["", "shipped files: estimate error and observed-information SE of ln q (reference)"]
for ds, r in sorted(se.items()):
    lines.append(ds + " | " + "  ".join(f"{k}: err {r[k]['err']:+.3f} se {r[k]['se']:.3f}" for k in KEYS))
(HERE / "calibration_table.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines[:10]))

# reference answers on the shipped hidden files, keyed by visit rows (for the exploit / isolation controls)
ans = {}
for ds, r in se.items():
    n = sum(1 for _ in open(TASK / "tests" / "data" / ds / "hidden_visits.csv")) - 1
    ans[str(n)] = r["estimate"]
(HERE / "oracle_answers.json").write_text(json.dumps(ans, indent=1), encoding="utf-8")
json.dump({"TOL_Q": tol_q, "TOL_Q23": tol_23}, open(HERE / "tolerances.json", "w"))

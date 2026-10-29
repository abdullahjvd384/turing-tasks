"""Calibration table (solution/evidence/calibration_table.txt) from the reference's live verifier run (shipped files),
the reference's fits on fresh realisations, and the comparator's fits (fits.jsonl)."""
import json, os, sys, math
TASK = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "tasks", "task-393492"))
rows = [json.loads(l) for l in open(os.path.join(TASK, "solution", "evidence", "fits.jsonl"))]
lines = ["method      dataset   k  n_hat   n_true  err_n    f_hat   f_true  err_f    seconds"]
worst = {}
for r in sorted(rows, key=lambda r: (r["method"], r["dataset"], r["k"])):
    if r["method"] not in ("reference", "comparator") or not r["dataset"].startswith("hidden_"):
        continue
    lines.append(f"{r['method']:11s} {r['dataset']} {r['k']}  {r['branching_ratio']:.4f}  {r['truth_n']:.4f}  {r['err_n']:+.4f}  "
                 f"{r['background_fraction']:.4f}  {r['truth_f']:.4f}  {r['err_f']:+.4f}  {r.get('seconds', '')}")
    for key in ("err_n", "err_f"):
        w = worst.get(key)
        if w is None or abs(r[key]) > abs(w[0]):
            worst[key] = (r[key], r["method"], r["dataset"], r["k"])
for key, tol in (("err_n", "TOL_N"), ("err_f", "TOL_F")):
    e, m, d, k = worst[key]
    t = math.ceil(round(1.25 * abs(e), 9) / 0.005) * 0.005
    lines.append(f"{tol}: 1.25 x {abs(e):.4f} ({m}, {d}, k = {k}) = {1.25 * abs(e):.4f} -> {t:.3f}")
out = "\n".join(lines) + "\n"
open(os.path.join(TASK, "solution", "evidence", "calibration_table.txt"), "w", newline="\n").write(out)
print(out)

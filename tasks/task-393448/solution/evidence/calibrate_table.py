"""Tolerances, replay files and control margins from the stored fits (dev/task-393448/fits/main/*.json).

Correct methods: the reference (ref_*), the approximation-free variant (exact_*) and the AR-level variant (ar_*) on
the six shipped hidden files and the validation realisations (seed + 1000 k). Rule, fixed before the results: each
tolerance is the smallest multiple of its step (0.005 for the matrix, the radius and the response fractions, 0.001
for the alarm share) that is at least 1.25 x the worst absolute error of the correct methods over all their fits.

Writes calibration_table.txt, oracle_answers.json (the reference on the hidden files, keyed by the SHA-256 of
calls.csv), replay_answers.json (the science controls, same keys), fixed_answer.json (the reference on development
dataset 1) and control_margins.txt (worst check / tolerance per control and file).

usage: python calibrate_table.py FITS_DIR
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
FITS = Path(sys.argv[1])
CORRECT = ("ref", "exact", "ar", "indep")
KEYS = (("dA", 0.005, "matrix entry"), ("drho", 0.005, "spectral radius"), ("df", 0.005, "response fraction"),
        ("dshare", 0.001, "alarm share"))
CONTROLS = ("marks", "thr7.4", "thr8.0", "plain", "norelay", "nolevel", "smoother_w2", "smoother_w10", "v392739",
            "window600", "window600x", "window1200")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


recs = {}
for f in sorted(FITS.glob("*.json")):
    if f.name.endswith(".output.json") or f.name == "jobs.json":
        continue
    r = json.loads(f.read_text())
    recs[f.stem] = r

lines = ["Calibration fits (absolute errors; drho and dshare signed): method_dataset | dA | drho | df | dshare | s", ""]
worst = {k: (0.0, "") for k, _, _ in KEYS}
n_ok = 0
for name, r in recs.items():
    if name.split("_")[0] not in CORRECT:
        continue
    if r.get("rc") != 0:
        lines.append(f"{name}: FAILED rc {r.get('rc')}")
        continue
    n_ok += 1
    lines.append(f"{name:32s} {r['dA']:.4f} {r['drho']:+.4f} {r['df']:.4f} {r['dshare']:+.5f} {r['secs']:6.0f}")
    for k, _, _ in KEYS:
        v = abs(r[k])
        if v > worst[k][0]:
            worst[k] = (v, name)
lines.append("")
lines.append(f"{n_ok} fits of the correct methods. Rule: smallest multiple of the step >= 1.25 x the worst error.")
tol = {}
for k, step, label in KEYS:
    w, who = worst[k]
    t = math.ceil(round(1.25 * w / step, 9)) * step
    tol[k] = round(t, 6)
    lines.append(f"{label:18s} worst {w:.4f} ({who}); 1.25 x {w:.4f} = {1.25 * w:.4f} -> {tol[k]:g}")
(HERE / "calibration_table.txt").write_text("\n".join(lines) + "\n", newline="\n")
print("\n".join(lines[-6:]))

hidden = TASK / "tests" / "data"
oracle, replay = {}, {c: {} for c in CONTROLS}
order = 0
for k in range(1, 7):
    key = sha(hidden / f"hidden_{k}" / "hidden_calls.csv")
    out = json.loads((FITS / f"ref_hidden_{k}.output.json").read_text())
    oracle[key] = dict(out, order=order, dataset=f"hidden_{k}")
    order += 1
    for c in CONTROLS:
        p = FITS / f"{c}_hidden_{k}.output.json"
        if p.exists():
            replay[c][key] = json.loads(p.read_text())
(HERE / "oracle_answers.json").write_text(json.dumps(oracle, indent=1), newline="\n")
(HERE / "replay_answers.json").write_text(json.dumps({c.replace(".", ""): v for c, v in replay.items()}, indent=1),
                                          newline="\n")
fixed = json.loads((FITS / "ref_dev_1.output.json").read_text())
(HERE / "fixed_answer.json").write_text(json.dumps(fixed, indent=1), newline="\n")

truth = json.loads((hidden / "ground_truth.json").read_text())
m = ["Control margins: worst check / tolerance per hidden file (> 1 fails that file); tolerances " +
     ", ".join(f"{k} {v:g}" for k, v in tol.items()), ""]
for c in CONTROLS:
    row = []
    for k in range(1, 7):
        p = FITS / f"{c}_hidden_{k}.output.json"
        if not p.exists():
            row.append("  n/a")
            continue
        o = json.loads(p.read_text()); t = truth[f"hidden_{k}"]
        A = np.asarray(o["response_matrix"], float)
        ratios = [np.abs(A - np.asarray(t["response_matrix"])).max() / tol["dA"],
                  abs(float(max(abs(np.linalg.eigvals(A)))) - t["spectral_radius"]) / tol["drho"],
                  np.abs(np.asarray(o["response_fraction"]) - np.asarray(t["response_fraction"])).max() / tol["df"],
                  abs(float(o["alarm_share"]) - t["alarm_share"]) / tol["dshare"]]
        row.append(f"{max(ratios):5.2f}")
    m.append(f"{c:14s} " + " ".join(row))
(HERE / "control_margins.txt").write_text("\n".join(m) + "\n", newline="\n")
print("\n".join(m))

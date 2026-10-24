"""Tolerance rule and calibration table for task 393490 (two-path version).

Rule, for each scored time: the smallest multiple of 0.01 that is at least 1.5 x the worst |ln(estimate / truth)| of
every correct fit: the reference on each shipped hidden file (with the run's own stopping rule, and continued by 400
further L-BFGS iterations: polish.jsonl), the reference on a fresh replicate, and the structurally independent
comparator. The factor 1.5 covers the spread between stopping points of the optimiser along weakly determined
directions of the path profiles. Writes calibration_table.txt and prints the constants."""
import glob
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
recs = []
for p in sorted(glob.glob(str(HERE / "ref_[ab].jsonl"))) + sorted(glob.glob(str(HERE / "rep_*.jsonl"))) + \
        sorted(glob.glob(str(HERE / "cmp_*.jsonl"))):
    recs += [json.loads(l) for l in open(p) if l.strip()]
for l in open(HERE / "polish.jsonl"):
    r = json.loads(l)
    recs.append({"name": r["name"], "r": 0, "method": "ref+polish", "err_ln_tau_ab": r["err_ln_tau_ab"],
                 "err_ln_tau_ba": r["err_ln_tau_ba"], "sec": r["sec"]})
recs = [r for r in recs if r["name"].startswith("hidden")]
lines = ["Tolerance rule: for each time, the smallest multiple of 0.01 that is at least the larger of 1.5 x the worst",
         "|ln(estimate / truth)| of every correct fit (reference with its stopping rule, reference continued by 400 L-BFGS",
         "iterations, reference on a fresh replicate, structurally independent comparator) and, over the shipped hidden",
         "files, |ln(estimate / truth)| + sqrt(6) se (reference, observed information: the bound lies at least 3.0",
         "log-likelihood units below the maximum in the quadratic approximation).", ""]
se = [json.loads(l) for l in open(HERE / "se.jsonl")]
tols = {}
for key in ("tau_ab", "tau_ba"):
    worst = max(abs(r[f"err_ln_{key}"]) for r in recs)
    ident = max(abs(r[f"err_ln_{key}"]) + math.sqrt(6) * r[f"se_ln_{key}"] for r in se)
    arg = max(se, key=lambda r: abs(r[f"err_ln_{key}"]) + math.sqrt(6) * r[f"se_ln_{key}"])
    tol = math.ceil(max(1.5 * worst, ident) * 100 - 1e-9) / 100
    tols[key] = tol
    lines.append(f"{key}_ms: worst error {worst:.4f}, 1.5 x worst {1.5 * worst:.4f}; identifiability need "
                 f"{ident:.4f} ({arg['name']}: {abs(arg[f'err_ln_{key}']):.4f} + sqrt(6) x {arg[f'se_ln_{key}']:.4f}) "
                 f"-> tolerance {tol:.2f}")
lines += ["", f"{'name':9s} {'r':>2s}  {'method':11s} {'err_ln_tau_ab':>13s} {'err_ln_tau_ba':>13s} {'sec':>6s}"]
for r in sorted(recs, key=lambda r: (r["name"], r["r"], r["method"])):
    lines.append(f"{r['name']:9s} {r['r']:>2d}  {r['method']:11s} {r['err_ln_tau_ab']:+13.4f} {r['err_ln_tau_ba']:+13.4f} {r['sec']:6.0f}")
(HERE / "calibration_table.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
print(json.dumps(tols))

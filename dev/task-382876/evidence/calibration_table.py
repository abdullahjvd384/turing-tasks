"""Markdown calibration table from calibration_runs.jsonl (hidden specs only)."""
import json, numpy as np
from pathlib import Path
TM, TQ = 0.25, 1.00
LABEL = {"oracle": "reference (flexible curve + lognormal-mixture sieve, joint likelihood)",
         "sieve_coarse": "variant: coarser sieve (16 components, half-day lattice, 7-day knots)",
         "hist_density": "variant: smoothed-histogram incubation density",
         "naive": "truncation ignored (lognormal, uniform in window)",
         "uniform_window": "uniform in window + truncation, lognormal (Reich 2009 / coarseDataTools)",
         "uniform_sieve": "uniform in window + truncation, flexible density",
         "exp_sieve": "one exponential growth rate + flexible density",
         "spline_lognormal": "flexible curve + lognormal",
         "spline_aic": "flexible curve + best of lognormal / gamma / Weibull / log-logistic",
         "narrow_only": "reference method on windows of at most 2 days only"}
rows = [json.loads(l) for l in (Path(__file__).parent / "calibration_runs.jsonl").read_text().splitlines()]
rows = [r for r in rows if r["spec"].startswith("hidden")]
reps = sorted({r["rep"] for r in rows})
print(f"| Estimator | Fits | Median error: median / worst | q95 error: median / worst | Line lists passed | All six passed, same replicate |")
print("|---|---|---|---|---|---|")
for k in LABEL:
    dm = np.array([r["est"][k][0] - r["truth"]["median"] for r in rows])
    dq = np.array([r["est"][k][1] - r["truth"]["q95"] for r in rows])
    ok = (np.abs(dm) <= TM) & (np.abs(dq) <= TQ)
    joint = [all((abs(r["est"][k][0] - r["truth"]["median"]) <= TM) and (abs(r["est"][k][1] - r["truth"]["q95"]) <= TQ)
                 for r in rows if r["rep"] == rep) for rep in reps]
    print(f"| {LABEL[k]} | {len(dm)} | {np.median(dm):+.2f} / {dm[np.argmax(np.abs(dm))]:+.2f} | {np.median(dq):+.2f} / {dq[np.argmax(np.abs(dq))]:+.2f} | {ok.mean():.0%} | **{np.mean(joint):.0%}** ({sum(joint)}/{len(joint)}) |")
secs = [r["sec"]["oracle"] for r in rows]
print(f"\nreference fit time in-process: median {np.median(secs):.1f} s, max {max(secs):.1f} s")

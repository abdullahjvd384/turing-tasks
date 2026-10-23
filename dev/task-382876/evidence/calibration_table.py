"""Markdown calibration table for #382876 from calibration_runs.jsonl (reference and positive variants)
and calibration_traps.jsonl (trap controls), at the tolerances in tests/test_state.py."""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TM, TQ = 0.20, 0.45
LABEL = {
    "oracle": "reference (arrival-day and departure-day factors, free or both 1 by BIC; lognormal-mixture sieve)",
    "sieve_coarse": "variant: coarser sieve, half-day lattice, 7-day knots, BIC selection",
    "hist_density": "variant: smoothed-histogram incubation density, BIC selection",
    "flat_risk": "relative risk ignored (risk follows the force of infection only)",
    "smooth_profile": "smooth position profile over the first and last seven days",
    "three_positions": "free factors for the first and last three days, no selection",
    "joint_curve": "one fitted case curve for window weights and truncation (exposure-window method)",
    "naive": "truncation ignored, uniform within the visit, lognormal",
    "uniform_stay": "uniform within the visit, truncation handled, lognormal (Reich et al. 2009)",
    "cond_lognormal": "correct position factors and force of infection, lognormal incubation",
    "cond_aic": "correct position factors, best of lognormal / gamma / Weibull / log-logistic",
}


def rows_of(name):
    return [json.loads(l) for l in (HERE / name).read_text().splitlines()]


def table(rows, keys):
    reps = sorted({r["rep"] for r in rows})
    out = []
    for k in keys:
        dm = np.array([r["est"][k][0] - r["truth"]["median"] for r in rows])
        dq = np.array([r["est"][k][1] - r["truth"]["q95"] for r in rows])
        ok = (np.abs(dm) <= TM) & (np.abs(dq) <= TQ)
        joint = [all(abs(r["est"][k][0] - r["truth"]["median"]) <= TM and abs(r["est"][k][1] - r["truth"]["q95"]) <= TQ
                     for r in rows if r["rep"] == rep) for rep in reps]
        out.append(f"| {LABEL[k]} | {len(dm)} | {dm[np.argmax(np.abs(dm))]:+.2f} | {dq[np.argmax(np.abs(dq))]:+.2f} | "
                   f"{ok.mean():.0%} | **{np.mean(joint):.0%}** ({sum(joint)}/{len(joint)}) |")
    return out


pos, trap = rows_of("calibration_runs.jsonl"), rows_of("calibration_traps.jsonl")
ref_med = max(abs(r["est"]["oracle"][0] - r["truth"]["median"]) for r in pos)
ref_q95 = max(abs(r["est"]["oracle"][1] - r["truth"]["q95"]) for r in pos)
rule = lambda w: 0.05 * math.ceil(round(1.2 * w / 0.05, 9))
assert abs(rule(ref_med) - TM) < 1e-9 and abs(rule(ref_q95) - TQ) < 1e-9, (rule(ref_med), rule(ref_q95))
print(f"Tolerances {TM:.2f} (median) / {TQ:.2f} (q95) days. Rule: the smallest multiple of 0.05 that is at least "
      f"1.2 x the reference's worst absolute error over its {len(pos)} calibration fits: 1.2 x {ref_med:.3f} = "
      f"{1.2 * ref_med:.3f} -> {TM:.2f}; 1.2 x {ref_q95:.3f} = {1.2 * ref_q95:.3f} -> {TQ:.2f}.\n")
print("| Estimator | Fits | Worst median error | Worst q95 error | Line lists passed | All six passed, same replicate |")
print("|---|---|---|---|---|---|")
print("\n".join(table(pos, ["oracle", "sieve_coarse", "hist_density"])))
print("\n".join(table(trap, list(trap[0]["est"]))))

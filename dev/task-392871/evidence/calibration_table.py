"""Markdown calibration table for #392871 from calibration_runs.jsonl (reference and positive variants)
and calibration_traps.jsonl (trap controls), at the tolerances in tests/test_state.py."""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TM, TQ = 0.20, 0.60
IDENT_GAP = (0.155, 0.329)   # identifiability worst case (logs/identifiability.log)
LABEL = {
    "oracle": "reference (BIC-selected stay-position factors, lognormal-mixture sieve)",
    "sieve_coarse": "informational, deliberately coarsened numerics (16-component sieve, half-day lattice, 7-day knots): biased on hidden_4 in every replicate, not a correct method at this precision",
    "hist_density": "structurally independent correct method: separately written likelihood and claim-delay EM (not the reference code), smoothed-histogram latency density instead of the lognormal-mixture sieve, BIC selection",
    "failure_trunc": "claim delay ignored: truncation on the failure day (the single-truncation default)",
    "right_only": "portal start ignored: claim day <= T only (the one-sided double-truncation template)",
    "flat_risk": "relative risk ignored (risk follows the exposure intensity only)",
    "smooth_profile": "informational variant: smooth position profile over the first and last seven days",
    "three_positions": "free factors for the first and last three days, no selection",
    "joint_curve": "one fitted claim curve for window weights and truncation (exposure-window method)",
    "naive": "truncation ignored, uniform within the stay, lognormal",
    "uniform_stay": "uniform within the stay, truncation handled, lognormal (Reich et al. 2009)",
    "cond_lognormal": "correct position factors and exposure intensity, lognormal latency",
    "cond_aic": "correct position factors, best of lognormal / gamma / Weibull / log-logistic",
}


def rows_of(name):
    """Fits of the hidden parameter sets only (the tolerance rule); the development sets were also
    calibrated and stay in the raw records as extra evidence."""
    rows = [json.loads(l) for l in (HERE / name).read_text().splitlines()]
    return [r for r in rows if r["spec"].startswith("hidden_")]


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
worst = lambda k, j, key: max(abs(r["est"][k][j] - r["truth"][key]) for r in pos)
ref_med, ref_q95 = worst("oracle", 0, "median"), worst("oracle", 1, "q95")
ind_med, ind_q95 = worst("hist_density", 0, "median"), worst("hist_density", 1, "q95")
rule = lambda *w: 0.05 * math.ceil(round(1.2 * max(w) / 0.05, 9))
assert abs(rule(ref_med, ind_med, IDENT_GAP[0]) - TM) < 1e-9 and abs(rule(ref_q95, ind_q95, IDENT_GAP[1]) - TQ) < 1e-9
print(f"Tolerances {TM:.2f} (median) / {TQ:.2f} (q95) days. Rule: each tolerance is the smallest multiple of 0.05 "
      f"that is at least 1.2 x the largest of (a) the reference's worst absolute error over its {len(pos)} calibration "
      f"fits, (b) the structurally independent method's worst absolute error over its {len(pos)} fits and (c) the "
      f"largest quantile gap the stated model leaves unidentified. Median: 1.2 x max({ref_med:.3f}, {ind_med:.3f}, "
      f"{IDENT_GAP[0]:.3f}) = {1.2 * max(ref_med, ind_med, IDENT_GAP[0]):.3f} -> {TM:.2f}; 95th percentile: "
      f"1.2 x max({ref_q95:.3f}, {ind_q95:.3f}, {IDENT_GAP[1]:.3f}) = {1.2 * max(ref_q95, ind_q95, IDENT_GAP[1]):.3f} "
      f"-> {TQ:.2f}.\n")
print("| Estimator | Fits | Worst median error | Worst q95 error | Claim files passed | All six passed, same replicate |")
print("|---|---|---|---|---|---|")
print("\n".join(table(pos, ["oracle", "sieve_coarse", "hist_density"])))
print("\n".join(table(trap, list(trap[0]["est"]))))

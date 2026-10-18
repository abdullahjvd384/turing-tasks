"""Markdown calibration table for #382828 from calibration_runs.jsonl (reference and positive variants)
and calibration_traps.jsonl (trap controls), at the tolerances in tests/test_state.py."""
import json
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TM, TQ = 0.25, 0.40
IDENT_GAP = (0.168, 0.367)   # identifiability worst case (logs/identifiability.log)
LABEL = {
    "oracle": "reference (BIC-selected stay-position factors, lognormal-mixture sieve)",
    "sieve_coarse": "informational: coarser sieve, half-day lattice, 7-day knots, BIC selection",
    "hist_density": "structurally independent correct method: separately written likelihood and report-delay EM (not the reference code), smoothed-histogram latency density instead of the lognormal-mixture sieve, BIC selection",
    "onset_trunc": "report delay ignored: truncation on the symptom day (the single-truncation default)",
    "right_only": "surveillance start ignored: report day <= T only (the one-sided double-truncation template)",
    "flat_risk": "relative risk ignored (risk follows the exposure intensity only)",
    "smooth_profile": "informational variant: smooth position profile over the first and last seven days",
    "three_positions": "free factors for the first and last three days, no selection",
    "joint_curve": "one fitted report curve for window weights and truncation (exposure-window method)",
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


def table(rows_all, keys):
    out = []
    for k in keys:
        rows = [r for r in rows_all if k in r["est"]]      # each estimator over the replicates it was run on
        if not rows:
            continue
        reps = sorted({r["rep"] for r in rows})
        dm = np.array([r["est"][k][0] - r["truth"]["median"] for r in rows])
        dq = np.array([r["est"][k][1] - r["truth"]["q95"] for r in rows])
        ok = (np.abs(dm) <= TM) & (np.abs(dq) <= TQ)
        joint = [all(abs(r["est"][k][0] - r["truth"]["median"]) <= TM and abs(r["est"][k][1] - r["truth"]["q95"]) <= TQ
                     for r in rows if r["rep"] == rep) for rep in reps]
        out.append(f"| {LABEL[k]} | {len(dm)} | {dm[np.argmax(np.abs(dm))]:+.2f} | {dq[np.argmax(np.abs(dq))]:+.2f} | "
                   f"{ok.mean():.0%} | **{np.mean(joint):.0%}** ({sum(joint)}/{len(joint)}) |")
    return out


pos = rows_of("calibration_runs.jsonl")
# the independent comparator was calibrated on fewer replicates, in its own file: merge by (spec, rep)
_by = {(r["spec"], r["rep"]): r for r in pos}
if (HERE / "calibration_runs_hist.jsonl").exists():
    for r in rows_of("calibration_runs_hist.jsonl"):
        _by[(r["spec"], r["rep"])]["est"].update(r["est"])
trap = rows_of("calibration_traps.jsonl") if (HERE / "calibration_traps.jsonl").exists() else []
ref_med = max(abs(r["est"]["oracle"][0] - r["truth"]["median"]) for r in pos)
print(f"reference fits: {len(pos)}")
ref_q95 = max(abs(r["est"]["oracle"][1] - r["truth"]["q95"]) for r in pos)
rule = lambda w: 0.05 * math.ceil(round(1.2 * w / 0.05, 9))
floor = lambda g: 0.05 * (math.floor(round(g / 0.05, 9)) + 1)          # smallest multiple of 0.05 above g
assert abs(max(rule(ref_med), floor(IDENT_GAP[0])) - TM) < 1e-9 and abs(max(rule(ref_q95), floor(IDENT_GAP[1])) - TQ) < 1e-9
print(f"Tolerances {TM:.2f} (median) / {TQ:.2f} (q95) days. Rule: each tolerance is the larger of (a) the "
      f"smallest multiple of 0.05 that is at least 1.2 x the reference's worst absolute error over its {len(pos)} "
      f"calibration fits (1.2 x {ref_med:.3f} = {1.2 * ref_med:.3f} -> {rule(ref_med):.2f}; 1.2 x {ref_q95:.3f} = "
      f"{1.2 * ref_q95:.3f} -> {rule(ref_q95):.2f}) and (b) the smallest multiple of 0.05 above the largest quantile "
      f"gap the stated model leaves unidentified ({IDENT_GAP[0]} -> {floor(IDENT_GAP[0]):.2f}; {IDENT_GAP[1]} -> "
      f"{floor(IDENT_GAP[1]):.2f}): median {TM:.2f}, q95 {TQ:.2f}.\n")
print("| Estimator | Fits | Worst median error | Worst q95 error | Report files passed | All six passed, same replicate |")
print("|---|---|---|---|---|---|")
print("\n".join(table(pos, ["oracle", "sieve_coarse", "hist_density"])))
if trap:
    print("\n".join(table(trap, list(trap[0]["est"]))))

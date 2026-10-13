"""Summarise calibration_runs.jsonl and apply the tolerance rule.

usage: python summarize_calibration.py <runs.jsonl> [tol_zp tol_slope tol_q1 tol_q2 tol_q3] [--md <table.md>]

Tolerance rule (one rule for every constant in tests/test_state.py):
    tolerance = smallest value on the grid >= max(1.25 x worst reference error,
                                                  worst error of the positive variant mix_alt)
with grid 0.005 mag for the zero-point and the scatter quantiles and 0.01 mag/dex for the slope.
The scatter-quantile tolerance is set separately for each graded line width (rows eta = 2.35,
2.55, 2.75 of scatter_quantiles), from the larger of the two percentile errors at that width.
Without tolerances on the command line the rule is applied to the rows of the file.

Prints, per variant: fits, worst errors, the share of surveys that pass, and the number of
replicates in which all six hidden parameter sets pass together (all checks, and the zero-point
and slope checks alone). --md writes the same as a Markdown table.
"""
import json
import math
import sys
from collections import defaultdict

import numpy as np

GRID = {"zp": 0.005, "slope": 0.01, "q": 0.005}
REFERENCE, POSITIVE = "reference", "mix_alt"
ENTRIES = ("q10@2.35", "q90@2.35", "q10@2.55", "q90@2.55", "q10@2.75", "q90@2.75")
LABEL = {
    "reference": "reference: two-population zero-mean scatter, fraction a free function of line width (17 knots, 0.05 dex), flexible width function, r² distance prior",
    "mix_alt": "positive variant: same fraction knots, separate scale for the second population, 4 spread knots, 9 width-function knots",
    "mix_res006": "same mixture with 14 fraction knots 0.06 dex apart (2.07, 2.13, ...), coarser than the plateaus at the graded widths",
    "mix_res010": "same mixture with 10 fraction knots 0.10 dex apart (as wide as the bands)",
    "mix_graded": "same mixture with fraction knots at the graded line widths only (2.3, 2.55, 2.8)",
    "mix_cz_exact": "reference scatter model, cz taken as the exact distance",
    "mix_coarse": "same mixture with 4 fraction knots 0.25 dex apart (the v4 reference)",
    "mix_linear": "same mixture with a fraction that is monotonic in line width (linear logit)",
    "linear_careless": "monotonic-fraction mixture + normal width function + log-linear spread + symmetric distance errors",
    "const_mix": "same mixture with a constant fraction (skewed scatter of constant shape)",
    "fixed_shape": "one normal scatter with width-dependent spread (fixed shape)",
    "const_scatter": "one normal scatter with constant spread",
    "fixed_cz_exact": "fixed-shape scatter + cz taken as the exact distance",
    "typical_careful": "fixed-shape scatter + normal width function + log-linear spread + symmetric distance errors",
    "observed_quantiles": "reference zero-point and slope + raw percentiles of the observed residuals",
}
CRUX = {"reference": "yes", "mix_alt": "yes", "mix_cz_exact": "yes"}


ETAS = (2.35, 2.55, 2.75)


def worst(rows):
    ez = max(abs(r["err_zp"]) for r in rows)
    es = max(abs(r["err_slope"]) for r in rows)
    eq = [max(max(abs(x) for x in r["err_q"][i]) for r in rows) for i in range(len(ETAS))]
    return ez, es, eq


def rule(ref, pos, grid):
    target = max(1.25 * ref, pos)
    return round(math.ceil(target / grid - 1e-9) * grid, 3), target


def main():
    args = sys.argv[1:]
    md = None
    if "--md" in args:
        i = args.index("--md"); md = args[i + 1]; del args[i:i + 2]
    rows = [json.loads(l) for l in open(args[0]) if l.strip()]
    by = defaultdict(list)
    for r in rows:
        by[r["variant"]].append(r)
    specs = sorted({r["spec"] for r in rows})
    lines = []
    if len(args) >= 6:
        tz, ts = float(args[1]), float(args[2]); tq = [float(x) for x in args[3:6]]
        lines.append(f"tolerances given: zero_point {tz}, slope {ts}, scatter quantiles {tq}")
    else:
        wr, wp = worst(by[REFERENCE]), worst(by[POSITIVE])
        items = [("zero_point", wr[0], wp[0], GRID["zp"]), ("slope", wr[1], wp[1], GRID["slope"])]
        items += [(f"scatter quantiles at eta = {e}", wr[2][i], wp[2][i], GRID["q"]) for i, e in enumerate(ETAS)]
        tols = []
        for name, a, b, g in items:
            t, target = rule(a, b, g)
            tols.append(t)
            lines.append(f"{name}: reference worst {a:.4f} x 1.25 = {1.25 * a:.4f}; {POSITIVE} worst {b:.4f}; "
                         f"max = {target:.4f} -> smallest multiple of {g} at or above it = {t}")
        tz, ts, tq = tols[0], tols[1], tols[2:]
    print("\n".join(lines))
    table = ["| Estimator | Resolves the shape along the whole axis | Fits | Worst \\|Δa\\| | Worst \\|Δb\\| | Worst quantile error at η = 2.35 / 2.55 / 2.75 | "
             "Surveys passed | All six passed, same replicate | Same, zero-point and slope only |", "|---|---|---|---|---|---|---|---|---|"]
    for v, rs in by.items():
        ez = np.array([r["err_zp"] for r in rs]); es = np.array([r["err_slope"] for r in rs])
        eq3 = np.abs(np.array([r["err_q"] for r in rs]))          # fits x 3 x 2
        eq = eq3.reshape(len(rs), -1)
        mq = eq.max(1)
        ok_ab = (np.abs(ez) <= tz) & (np.abs(es) <= ts)
        ok = ok_ab & np.all(eq3.max(2) <= np.array(tq)[None, :], axis=1)
        reps, reps_ab = defaultdict(dict), defaultdict(dict)
        for r, o, oab in zip(rs, ok, ok_ab):
            reps[r["rep"]][r["spec"]] = o; reps_ab[r["rep"]][r["spec"]] = oab
        full = [all(d.values()) for d in reps.values() if len(d) == len(specs)]
        full_ab = [all(d.values()) for d in reps_ab.values() if len(d) == len(specs)]
        per = ", ".join(f"{n} {np.abs(eq[:, k]).max():.3f}" for k, n in enumerate(ENTRIES[:eq.shape[1]]))
        print(f"\n{v}: {len(rs)} fits, worst |zp| {np.abs(ez).max():.4f}, worst |slope| {np.abs(es).max():.4f}, "
              f"worst |q| {mq.max():.4f} (per entry {per}); smallest max-quantile error {mq.min():.4f}; "
              f"surveys passed {ok.mean():.0%}; joint (all {len(specs)}) {sum(full)}/{len(full)}; joint on zp+slope only {sum(full_ab)}/{len(full_ab)}; "
              f"median {np.median([r['sec'] for r in rs]):.0f} s")
        for s in specs:
            k = [i for i, r in enumerate(rs) if r["spec"] == s]
            if not k:
                continue
            print(f"   {s}: n={len(k)} zp med {np.median(ez[k]):+.4f} max|{np.abs(ez[k]).max():.4f}| "
                  f"| slope med {np.median(es[k]):+.3f} max|{np.abs(es[k]).max():.3f}| "
                  f"| q max-err min {mq[k].min():.3f} med {np.median(mq[k]):.3f} max {mq[k].max():.3f} | pass {ok[k].mean():.0%}")
        table.append(f"| {LABEL.get(v, v)} (`{v}`) | {CRUX.get(v, 'no')} | {len(rs)} | {np.abs(ez).max():.4f} | {np.abs(es).max():.4f} | "
                     f"{' / '.join(f'{x:.3f}' for x in eq3.max(2).max(0))} | {ok.mean():.0%} | {sum(full)}/{len(full)} | {sum(full_ab)}/{len(full_ab)} |")
    if md:
        nrep = len({r["rep"] for r in rows})
        head = [f"# Calibration v6 ({nrep} replicates x {len(specs)} hidden parameter sets, fresh seeds)", "",
                "Each fit is scored like a hidden survey: zero-point, slope and the six scatter quantiles "
                "(10th and 90th percentiles at η = 2.35, 2.55 and 2.75) against the generating values. "
                "\"Worst quantile error\" is the largest of the six absolute errors over all fits; "
                "\"smallest\" is the best fit's largest quantile error.", "",
                f"Tolerances: zero_point {tz} mag, slope {ts} mag/dex, scatter quantiles {tq[0]} / {tq[1]} / {tq[2]} mag "
                f"at η = 2.35 / 2.55 / 2.75.", ""]
        head += ["Rule: " + l for l in lines] + [""]
        with open(md, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(head + table) + "\n")


if __name__ == "__main__":
    main()

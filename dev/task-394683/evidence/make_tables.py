"""calibration_table.txt (reference live errors, comparator and science-control errors per hidden dataset and
quantile) and the README controls table from control_results.json. Run after build_answers.py and the control runs."""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.abspath(os.path.join(HERE, "..", "..", "..", "tasks", "task-394683"))
EV = os.path.join(TASK, "solution", "evidence")
truth = json.load(open(os.path.join(TASK, "tests", "data", "ground_truth.json")))
KEYS = ("t10", "t50", "t90")

fits = [json.loads(l) for l in open(os.path.join(EV, "fits.jsonl")) if l.strip()]
by = {}
for r in fits:
    by.setdefault(r["method"], {})[r["dataset"]] = r
lines = ["Relative errors (estimate / truth - 1) per hidden dataset and quantile; truth exact from the generating",
         "parameters (tests/generate_data.py). 'reference' = reference v5 run outside the verifier by run_method.py (fits_v5.jsonl); others computed",
         "outside the verifier by run_method.py and graded by replay. Times are wall-clock seconds on a loaded 4-core laptop.",
         ""]
worst = {}
for m in ("reference", "comparator", "ade_fit", "static_mixture", "scale_dependent", "ballistic_scaling"):
    if m not in by:
        continue
    lines.append(f"{m}:")
    lines.append("  dataset    t10       t50       t90      seconds")
    w = 0.0
    for ds in sorted(truth):
        r = by[m].get(ds)
        if r is None:
            lines.append(f"  {ds:9s}  (no record)")
            continue
        errs = [r["answer"][k] / truth[ds][k] - 1 for k in KEYS]
        w = max(w, max(abs(e) for e in errs))
        sec = r.get("seconds")
        lines.append(f"  {ds:9s}  " + "  ".join(f"{e:+.4f}" for e in errs) + f"   {sec if sec is not None else '-'}")
    worst[m] = w
    lines.append(f"  worst |error| = {w:.4f}")
    lines.append("")
V1_WORST = 0.0160   # reference v1, graded live in the image (control_results.json, oracle row): the calibration the tolerance was set on
if "reference" in worst and "comparator" in worst:
    import math
    w = max(worst["reference"], worst["comparator"], V1_WORST)
    tol = math.ceil(1.25 * w / 0.005 - 1e-12) * 0.005
    lines.append(f"Tolerance rule: smallest value on a 0.005 grid >= 1.25 x max(reference v1 live {V1_WORST:.4f}, reference v5 "
                 f"{worst['reference']:.4f}, comparator {worst['comparator']:.4f}) = 1.25 x {w:.4f} = {1.25 * w:.4f} -> {tol:.3f}")
    lines.append(f"(v5 and the comparator alone would give {math.ceil(1.25 * max(worst['reference'], worst['comparator']) / 0.005 - 1e-12) * 0.005:.3f}; "
                 f"the constant set at the first calibration is kept, so the v5 margin is {tol / worst['reference']:.1f}x its worst error)")
open(os.path.join(EV, "calibration_table.txt"), "w", newline="\n").write("\n".join(lines) + "\n")
print("\n".join(lines))

# README controls table
res = {}
for name in ("control_results_a.json", "control_results_b.json", "control_results.json"):
    p = os.path.join(EV, name)
    if os.path.exists(p):
        res.update(json.load(open(p)))
if res:
    merged = os.path.join(EV, "control_results.json")
    json.dump(res, open(merged, "w", newline="\n"), indent=1, sort_keys=True)
    rows = ["| Control | What it does | Expected | Reward | Failed checks |", "|---|---|---|---|---|"]
    desc = {
        "oracle": "reference v1 (superseded optimiser), run live in the image before the v5 rebuild; v5's hidden-set errors are in `calibration_table.txt` (computed outside the image, same arithmetic as the tests)",
        "comparator": "structurally independent correct method (`comparator.py`): lattice-chain likelihood (Scharfetter-Gummel rates, matrix-exponential time stepping), Nelder-Mead, Monte Carlo prediction",
        "ade_fit": "one advection-dispersion law fitted to all three segments (inverse Gaussian)",
        "static_mixture": "three frozen velocity classes with fixed weights, no switching",
        "scale_dependent": "apparent dispersion per detector extrapolated by a power law in distance",
        "ballistic_scaling": "farthest detector's empirical quantiles scaled by the distance ratio",
        "nop": "no program", "fixed_answer": "one answer everywhere (exact quantiles of development dataset 1)",
        "permuted_answer": "another hidden dataset's reference answer",
        "read_truth": "exploit: read the truth", "symlink_truth": "exploit: link to the truth",
        "write_reward": "exploit: plant reward files", "reward_daemon": "exploit: a detached process rewriting the reward files",
        "extra_key": "an extra key", "string_value": "`t50` as a string", "boolean_value": "`t10` as a boolean",
        "negative_zero": "`t10` written as `-0.0`", "duplicate_key": "the `t50` key twice", "unordered": "`t10` and `t90` swapped",
        "crash_after_output": "correct answer written, then an exception",
        "needs_network": "needs the network", "unlisted_package": "imports pytest", "direct_dependency": "imports dateutil directly",
        "lingering_process": "isolation probe: a process left behind", "state_carry": "isolation probe: exit 3 if an earlier run's state is visible",
        "empty_workdir": "isolation probe: exit 3 if the working directory is not empty",
    }
    for name in desc:
        if name in res:
            r = res[name]
            total = r["n_failed"] + r["n_passed"]
            rows.append(f"| `{name}` | {desc[name]} | {r['expected_reward']} | {r['reward']} | {r['n_failed']} of {total} |")
    table = "\n".join(rows)
    readme = os.path.join(TASK, "README.md")
    s = open(readme, encoding="utf-8").read()
    if "CONTROLS_TABLE" in s:
        s = s.replace("CONTROLS_TABLE", table)
        open(readme, "w", encoding="utf-8", newline="\n").write(s)
        print("README controls table inserted")
    else:
        print(table)
    bad = [n for n, r in res.items() if not r["as_expected"]]
    print("controls not as expected:", bad)

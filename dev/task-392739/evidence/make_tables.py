"""calibration_table.txt (reference live errors, comparator and science-control errors per hidden dataset and
quantile) and the README controls table from control_results.json. Run after build_answers.py and the control runs."""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.abspath(os.path.join(HERE, "..", "..", "..", "tasks", "task-392739"))
EV = os.path.join(TASK, "solution", "evidence")
truth = json.load(open(os.path.join(TASK, "tests", "data", "ground_truth.json")))
KEYS = ("t10", "t50", "t90")

fits = [json.loads(l) for l in open(os.path.join(EV, "fits.jsonl")) if l.strip()]
by = {}
for r in fits:
    by.setdefault(r["method"], {})[r["dataset"]] = r
lines = ["Relative errors (estimate / truth - 1) per hidden dataset and quantile; truth exact from the generating",
         "parameters (tests/generate_data.py). 'reference' = solution/estimate.py run outside the verifier by run_method.py",
         "(the live in-image run is the oracle row of control_results.json); the comparator and the science controls were",
         "computed outside the verifier by run_method.py and graded by replay. Times are wall-clock seconds on a 4-core laptop",
         "running two datasets at once.",
         ""]
worst = {}
for m in ("reference", "comparator", "stationary_entry", "free_entry_prevalent", "free_entry_stationary", "static_classes",
          "ignore_dropout", "marker_free", "prevalent_ignore_dropout", "residual_weibull"):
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
if "reference" in worst and "comparator" in worst:
    import math
    w = max(worst["reference"], worst["comparator"])
    tol = math.ceil(1.25 * w / 0.005 - 1e-12) * 0.005
    lines.append(f"Tolerance rule: smallest value on a 0.005 grid >= 1.25 x max(reference {worst['reference']:.4f}, comparator "
                 f"{worst['comparator']:.4f}) = 1.25 x {w:.4f} = {1.25 * w:.4f} -> {tol:.3f}")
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
        "oracle": "the reference (`solution/estimate.py`), run live in the verifier image",
        "comparator": "structurally independent correct method (`comparator.py`): discrete-time lattice hidden Markov chain, EM (Baum-Welch) with a free entry law, onset law by inverting the discrete length-bias relation, lattice recursion for the prediction",
        "stationary_entry": "hidden Markov model with the entry law tied to the stationary law (cohort treated as representative)",
        "free_entry_prevalent": "free entry law, used as the onset law (cohort treated as incident)",
        "free_entry_stationary": "free entry law for the fit, stationary law used as the onset law",
        "static_classes": "latent classes without switching (static mixture), fitted weights used as the onset law",
        "ignore_dropout": "the reference model with loss to follow-up treated as non-informative censoring",
        "marker_free": "exit data alone (phase-type law with a free entry law), stationary law used as the onset law",
        "prevalent_ignore_dropout": "two mistakes combined: free entry law used as the onset law and dropout treated as non-informative censoring",
        "residual_weibull": "Weibull law fitted to the exit times from enrolment, its quantiles used as the answer",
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

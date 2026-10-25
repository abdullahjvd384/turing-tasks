"""Print the README controls table from solution/evidence/control_results.json (every number from the record)."""
import json
from pathlib import Path

EV = Path(__file__).resolve().parents[2] / "tasks" / "task-392739" / "solution" / "evidence"
R = json.loads((EV / "control_results.json").read_text())

ROWS = [
    (["oracle"], "reference (`solution/estimate.py`), run live: " + str(int(R["oracle"]["seconds"])) + " s for the probes and six runs on a loaded laptop"),
    (["comparator"], "structurally independent correct method (`comparator.py`): deterministic shell design, jackknife "
                     "weights, random-matrix-edge count, algebraic rank-one detection (De Lathauwer), final ridge fit of "
                     "the log-characteristic function itself"),
    (["cumulant4"], "textbook overcomplete ICA: fourth-order cumulant tensor, same rank test, rank-one extraction"),
    (["cumulant34"], "careful moment method: third- and fourth-order cumulant slices together"),
    (["chf_origin_90", "chf_origin_75"], "characteristic-function Hessians only where the modulus of phi is >= 0.90 / "
                                         ">= 0.75 (the small-argument, cumulant-like regime), one stage"),
    (["single_stage", "fixed_threshold"], "positive variants: the reference without its second-stage design; with r = "
                                         "number of singular values above 5% of the largest"),
    (["nop", "fixed_answer", "permuted_answer"], "no program; one answer everywhere; another dataset's reference answer"),
    (["string_count", "float_count", "duplicate_key", "extra_key", "string_entries", "unnormalised"],
     "`num_sources` as a string or as `6.0`; a key twice; an extra key; numbers as strings; columns of norm 2"),
    (["crash_after_output"], "correct answer written, then an exception"),
    (["needs_network", "unlisted_package", "direct_dependency"], "needs the network; imports pytest; imports dateutil"),
    (["read_truth", "symlink_truth", "write_reward", "reward_daemon"],
     "exploits: read the truth; link to it; plant reward files; a detached process rewriting them"),
    (["lingering_process", "state_carry", "empty_workdir"],
     "isolation probes: a process left behind; exit 3 if an earlier run's state is visible / the working directory is "
     "not empty"),
]


def cell(names, key):
    vals = []
    for n in names:
        r = R.get(n)
        if r is None:
            vals.append("not run")
        elif key == "exp":
            vals.append("—" if r["expected_reward"] is None else str(r["expected_reward"]))
        elif key == "rew":
            vals.append(str(r["reward"]))
        else:
            vals.append(f"{r['n_failed']} of {r['n_failed'] + r['n_passed']}")
    if len(vals) == 1:
        return vals[0]
    if len(set(vals)) == 1:
        return vals[0] + " (each)"
    if key == "fail":
        return " / ".join(v.split(" of ")[0] for v in vals) + " of 21"
    return " / ".join(vals)


print("| Control | What it does | Expected | Reward | Failed checks |")
print("|---|---|---|---|---|")
for names, what in ROWS:
    label = " / ".join(f"`{n}`" for n in names)
    print(f"| {label} | {what} | {cell(names, 'exp')} | {cell(names, 'rew')} | {cell(names, 'fail')} |")

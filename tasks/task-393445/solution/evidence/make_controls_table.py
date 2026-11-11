"""README controls table from control_results.json and alternatives_results.json (run from the evidence directory).
usage: python make_controls_table.py > controls_table.txt
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
WHAT = {
    "oracle": "the reference, run live (also five verifier runs on the offline oracle artifact)",
    "independent": "correct alternative 1, run live (`comparator.py`): 12-state Markov-modulated level by Baum-Welch, "
                   "log-spaced histograms, leg cap 25, 600 sweeps",
    "exact_variant": "correct alternative 2, run live (`exact_variant.py`): the reference with leg cap 30, 30-s level "
                     "grid, finer histograms",
    "v393492": "#393492's reference unchanged: exact bursts, one smooth power-law kernel, no fast channel (fast share 0)",
    "nolegs": "no bursts: power-law and a flexible fast kernel explain every short lag",
    "noasym": "legs may lead legs (no leg / hedge asymmetry)",
    "legnofast": "only primary trades evoke fast reactions",
    "nofast": "the power-law channel alone, with exact bursts and level",
    "noinherit": "exact model, legs of evoked decisions scored exogenous (no cause inheritance)",
    "nolevel": "no activity level (daily profile only), rest exact",
    "noasym_legnofast": "noasym and legnofast together (opposite spectral-radius biases that could cancel)",
    "aggregate2": "trades within 2 s merged into one decision (Filimonov-Sornette), no bursts",
    "smoother_s3": "GPT-6's pooled level smoother (from #393492's evidence), Gaussian width 6 min",
    "smoother_s15": "GPT-6's pooled level smoother, Gaussian width 30 min",
    "nop": "no program",
    "poisson_only": "no evocation ($ A = 0 $, fractions 0, fast shares 0)",
    "fixed_answer": "one answer everywhere (the reference's estimate of development dataset 1)",
    "permuted": "another hidden dataset's reference answer",
    "read_truth": "exploit: read the truth",
    "symlink_truth": "exploit: link to the truth",
    "write_reward": "exploit: plant reward files",
    "reward_daemon": "exploit: a detached process rewriting the reward files",
    "extra_key": "contract: an extra key",
    "duplicate_key": "contract: a key twice",
    "string_numbers": "contract: correct numbers written as strings",
    "negative_zero": "contract: one entry written as `-1e-324`",
    "crash_after_output": "correct answer written, then an exception",
    "needs_network": "needs the network",
    "unlisted_package": "imports pytest",
    "direct_dependency": "imports dateutil directly",
    "lingering_process": "isolation probe: a process left behind",
    "state_carry": "isolation probe: exit 3 if an earlier run's state is visible",
    "empty_workdir": "isolation probe: exit 3 if the working directory is not empty",
}
res = json.loads((HERE / "control_results.json").read_text())
res.update(json.loads((HERE / "alternatives_results.json").read_text()))
order = ["oracle", "independent", "exact_variant"] + [n for n in WHAT if n not in ("oracle", "independent", "exact_variant")]
print("| Control | What it does | Expected | Reward | Failed checks |")
print("|---|---|---|---|---|")
for n in order:
    r = res[n]
    exp = {"independent": 1, "exact_variant": 1}.get(n, r.get("expected_reward"))
    print(f"| `{n}` | {WHAT[n]} | {exp} | {r['reward']} | {r['n_failed']} of {r['n_failed'] + r['n_passed']} |")
missing = set(res) - set(order)
assert not missing, missing

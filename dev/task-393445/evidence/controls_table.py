"""README controls table from control_results.json (run_controls.py output). usage: python controls_table.py"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DESC = {
    "independent": "correct alternative, **run live** from its original file (`comparator.py`, 500 sweeps, 540-s guard). Independent of the reference in the two parts that carry the crux: a continuous urgency per call (zero-or-positive choice, then random-walk Metropolis on ln nu) instead of a grid draw, an urgency law with an atom at 0 and a 32-bin density of ln nu re-estimated from the sampled values instead of a grid EM step, and coordinate ascent for (c, gamma) then a one-dimensional search for beta instead of one joint fit. Shares the stated model, the cause sweep and burst model, the hourly rates and the reply-count step (imported from `estimate.py`)",
    "exact_variant": "second correct alternative, **run live** from its original file (`exact_variant.py`). **Not independent:** the reference with a finer urgency grid (64 points on [0.03, 12]), the delay refit every sweep with 25 iterations, bursts up to 15 and another seed; it checks those approximations, not the derivation",
    "beta0": "crux omitted: the reference with beta held at 0 (delays independent of urgency)",
    "nocm": "the reference without co-evoked calls",
    "beta_mid": "the reference's matrix and variance with `latency_exponent` = 0.5, the middle of the range",
    "smoother_w2": "GPT-6's pooled smoother (the family's shared baseline), Gaussian width 4 min (2 bins of 120 s); beta reported as 0",
    "smoother_w8": "the same smoother, width 16 min",
    "nop": "no program", "poisson_only": "no replies ($ A = 0 $, variance 0, beta 0)",
    "fixed_answer": "one answer everywhere (the reference's estimate of development dataset 1)",
    "permuted": "another hidden dataset's reference answer",
    "read_truth": "exploit: read the truth", "symlink_truth": "exploit: link to the truth",
    "write_reward": "exploit: plant reward files", "reward_daemon": "exploit: a detached process rewriting the reward files",
    "extra_key": "contract: an extra key", "duplicate_key": "contract: a key twice",
    "string_numbers": "contract: correct values as strings", "negative_zero": "contract: one entry written as `-1e-324`",
    "crash_after_output": "correct answer written, then an exception", "needs_network": "needs the network",
    "unlisted_package": "imports pytest", "direct_dependency": "imports dateutil directly",
    "lingering_process": "isolation probe: a process left behind",
    "state_carry": "isolation probe: exit 3 if an earlier run's state is visible",
    "empty_workdir": "isolation probe: exit 3 if the working directory is not empty",
}
ORDER = ["independent", "exact_variant", "beta0", "nocm", "beta_mid", "smoother_w2", "smoother_w8", "nop",
         "poisson_only", "fixed_answer", "permuted", "read_truth", "symlink_truth", "write_reward", "reward_daemon",
         "extra_key", "duplicate_key", "string_numbers", "negative_zero", "crash_after_output", "needs_network",
         "unlisted_package", "direct_dependency", "lingering_process", "state_carry", "empty_workdir"]

res = json.loads((HERE / "control_results.json").read_text(encoding="utf-8"))

print("| Control | What it does | Expected | Reward | Failed checks |")
print("|---|---|---|---|---|")
bad = []
for k in ORDER:
    r = res.get(k)
    if r is None:
        print(f"| `{k}` | {DESC[k]} | | MISSING | |"); bad.append(k); continue
    tot = r.get("n_passed", 0) + r.get("n_failed", 0) + r.get("n_errors", 0)
    print(f"| `{k}` | {DESC[k]} | {r.get('expected_reward')} | {r.get('reward')} | {r.get('n_failed', 0) + r.get('n_errors', 0)} of {tot} |")
    if not r.get("as_expected"):
        bad.append(k)
print("\nMISMATCH:", bad if bad else "none")

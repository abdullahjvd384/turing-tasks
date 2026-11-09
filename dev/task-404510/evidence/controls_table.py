"""README controls table of #404510 from the verifier results (control_results_light.json, control_results_alt.json).
usage: python controls_table.py   (prints the markdown table; stdlib only)"""
import json
from pathlib import Path

EV = Path(__file__).resolve().parent
DESC = {
    "independent": "correct alternative, **run live** from its original file (`independent.py`, 200 sweeps, 540-s guard). "
                   "Self-contained (imports nothing from `estimate.py`). Independent of the reference in the level model "
                   "(8-state free-rate hidden Markov level by Baum-Welch, against a 40-point log grid by forward filtering "
                   "and backward sampling), the hidden-cascade proposal (thinning of every event's offspring process, "
                   "against time bins), the threshold lookup, the kappa criterion and the (c, p) optimiser; it shares the "
                   "stated model and the stochastic-EM scheme",
    "exact_variant": "second correct alternative, **run live** from its original file (`exact_variant.py`). **Not "
                     "independent of the reference:** the same code with its approximations removed (ten times finer "
                     "bins, every masker binned, 61-point level grid) and other seeds, so it is a sensitivity check",
    "naive": "the reference without the incompleteness model: ETAS with the level on the recorded catalog (missed = 0)",
    "thinned": "masking modelled as in the reference, missed events imputed but never parents (they trigger nothing)",
    "nolevel": "the reference without a forcing level (constant background)",
    "smoother_w2": "the reference with the level replaced by a Gaussian kernel smoother of the sampled background events, width 2 days",
    "smoother_w20": "the same smoother, width 20 days",
    "highcut": "standard practice: completeness raised to M 4.0 and ETAS fitted above it, no masking model (missed = 0)",
    "nop": "no program",
    "poisson_only": "no triggering (alpha 0, b 1, both fractions 0, no missed events)",
    "fixed_answer": "one answer everywhere (the reference's estimate of development dataset 1)",
    "permuted": "another hidden dataset's reference answer",
    "read_truth": "exploit: read the truth",
    "symlink_truth": "exploit: link to the truth",
    "write_reward": "exploit: plant reward files",
    "reward_daemon": "exploit: a detached process rewriting the reward files",
    "extra_key": "contract: an extra key",
    "duplicate_key": "contract: a key twice",
    "string_numbers": "contract: numbers as strings",
    "negative_zero": "contract: `alpha` written as `-1e-324`",
    "crash_after_output": "correct answer written, then an exception",
    "needs_network": "needs the network",
    "unlisted_package": "imports pytest",
    "direct_dependency": "imports dateutil directly",
    "lingering_process": "isolation probe: a process left behind",
    "state_carry": "isolation probe: exit 3 if an earlier run's state is visible",
    "empty_workdir": "isolation probe: exit 3 if the working directory is not empty",
}
res = {}
for f in ("control_results_alt.json", "control_results_light.json"):
    if (EV / f).exists():
        res.update(json.loads((EV / f).read_text()))
print("| Control | What it does | Expected | Reward | Failed checks |")
print("|---|---|---|---|---|")
print("| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact (Validation runs) | 1 | 1 | 0 of 40 |")
for name in DESC:
    r = res.get(name)
    if r is None:
        print(f"| `{name}` | {DESC[name]} | ? | MISSING | - |")
        continue
    print(f"| `{name}` | {DESC[name]} | {r['expected_reward']} | {r['reward']} | {r['n_failed']} of "
          f"{r['n_failed'] + r['n_passed']} |")
bad = [n for n, r in res.items() if not r.get("as_expected")]
print()
print("not as expected:", bad or "none", "| graded:", len(res))

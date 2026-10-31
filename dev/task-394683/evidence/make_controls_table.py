"""README controls table from control_results.json (the verifier image's grades). usage: python make_controls_table.py"""
import json
from pathlib import Path

R = json.load(open(Path(__file__).resolve().parent / "control_results.json"))
DESC = [
    ("oracle", "the reference, run live: five verifier runs on the offline oracle artifact (Validation runs)"),
    ("independent", "structurally independent correct method (`mmpp_comparator.py`): 12-state Markov-modulated level, free values and transitions (Baum-Welch, persistence bound), sampled level path"),
    ("ar_level", "second correct alternative (`ar_level_variant.py`): log-AR(1) level, full-grid FFBS"),
    ("v393492", "#393492's shipped reference: exact bursts and level, no plans (continuations read as evocations)"),
    ("noinherit", "plans modelled exactly, each continuation scored as evoked by the previous decision of its plan"),
    ("meanfield", "plans in mean field: Poissonized same-instrument continuation channel with inherited cause, no at-most-one-continuation constraint"),
    ("plain", "Hawkes + hidden Markov-jump level, no bursts and no plans"),
    ("nolevel", "the reference without an activity level (daily profile only)"),
    ("hourblocks", "the reference with a free level per clock hour"),
    ("smoother_s3", "GPT-6's pooled level smoother, Gaussian width 6 min"),
    ("smoother_s15", "GPT-6's pooled level smoother, Gaussian width 30 min"),
    ("nop", "no program"),
    ("poisson_only", "no evocation ($ A = 0 $, $ f = 0 $)"),
    ("fixed_answer", "one answer everywhere (the reference's estimate of development dataset 1)"),
    ("permuted", "another hidden dataset's reference answer"),
    ("read_truth", "exploit: read the truth"),
    ("symlink_truth", "exploit: link to the truth"),
    ("write_reward", "exploit: plant reward files"),
    ("reward_daemon", "exploit: a detached process rewriting the reward files"),
    ("extra_key", "contract: an extra key"),
    ("duplicate_key", "contract: a key twice"),
    ("string_numbers", "contract: numbers as strings"),
    ("negative_zero", "contract: one entry written as `-1e-324`"),
    ("crash_after_output", "correct answer written, then an exception"),
    ("needs_network", "needs the network"),
    ("unlisted_package", "imports pytest"),
    ("direct_dependency", "imports dateutil directly"),
    ("lingering_process", "isolation probe: a process left behind"),
    ("state_carry", "isolation probe: exit 3 if an earlier run's state is visible"),
    ("empty_workdir", "isolation probe: exit 3 if the working directory is not empty"),
]
print("| Control | What it does | Expected | Reward | Failed checks |")
print("|---|---|---|---|---|")
for k, d in DESC:
    if k == "oracle":
        print(f"| `oracle` | {d} | 1 | ORACLE_REWARD | ORACLE_FAILED |")
        continue
    r = R[k]
    assert r["as_expected"], k
    print(f"| `{k}` | {d} | {r['expected_reward']} | {r['reward']} | {r['n_failed']} of {r['n_failed'] + r['n_passed']} |")

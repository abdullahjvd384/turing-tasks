"""README controls table from control_results.json (the verifier image's grades). usage: python make_controls_table.py"""
import json
from pathlib import Path

R = json.load(open(Path(__file__).resolve().parent / "control_results.json"))
DESC = [
    ("oracle", "the reference, run live: five verifier runs on the offline oracle artifact (Validation runs)"),
    ("independent", "comparator (`mmpp_comparator.py`): 12-state Markov-modulated level, grid Gibbs for unrecorded-call times, full augmented-likelihood M-step, 800 sweeps"),
    ("ar_level", "second correct alternative (`ar_level_variant.py`): log-AR(1) level, full-grid FFBS"),
    ("exact_variant", "third correct alternative (`exact_variant.py`): the reference without its approximations"),
    ("plain", "#393534's reference: exact co-evoked clusters and level, no unrecorded calls"),
    ("unrec_meanfield", "unrecorded species at first order: a constant evoked rate per species, counted as responses"),
    ("unrec_level", "unrecorded species absorbed into a shared fast level common to all species"),
    ("meanfield", "co-evoked calls in mean field (Poisson numbers after every exogenous call), rest exact"),
    ("nolevel", "no activity level (daily profile only), rest exact"),
    ("smoother_s3", "GPT-6's pooled level smoother, Gaussian width 6 min"),
    ("smoother_s15", "GPT-6's pooled level smoother, Gaussian width 30 min"),
    ("nop", "no program"),
    ("poisson_only", "no responses ($ A = 0 $, $ f = 0 $)"),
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

"""README controls table from control_results.json (the verifier image's grades). usage: python make_controls_table.py"""
import json
from pathlib import Path

R = json.load(open(Path(__file__).resolve().parent / "control_results.json"))
DESC = [
    ("oracle", "the reference, run live: five verifier runs on the offline oracle artifact (Validation runs)"),
    ("independent", "comparator (`variants.py`, product-form efficacy over the ages of the earlier spikes with a count term, log-AR(1) level, full-matrix forward-backward)"),
    ("ar_level", "second correct alternative (`variants.py`): the reference's efficacy table with a log-AR(1) level"),
    ("noeff", "every efficacy 1: a linear Hawkes EM with the hidden level handled exactly"),
    ("rho_capped", "the reference's own fit projected to spectral radius 0.99 (stationarity constraint)"),
    ("tm", "Tsodyks-Markram depression with exponential recovery fitted in place of the efficacy table"),
    ("renewal", "efficacy a function of the time since the neuron's latest spike only"),
    ("nolevel", "no network-state level (within-block profile only), rest exact"),
    ("smoother_diag", "GPT-6's pooled level smoother (linear Hawkes), its own width diagnostic"),
    ("smoother_s2", "GPT-6's pooled level smoother, Gaussian width 240 ms"),
    ("smoother_s8", "GPT-6's pooled level smoother, Gaussian width 960 ms"),
    ("nop", "no program"),
    ("poisson_only", "no evoked spikes ($ A = 0 $, $ f = 0 $)"),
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
    if r["expected_reward"] is None:
        r = dict(r, expected_reward="none (informational)")
    print(f"| `{k}` | {d} | {r['expected_reward']} | {r['reward']} | {r['n_failed']} of {r['n_failed'] + r['n_passed']} |")

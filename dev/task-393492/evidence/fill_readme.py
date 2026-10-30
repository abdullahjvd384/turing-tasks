"""Fill the README controls table from control_results.json (graded by the verifier image) and the validation-run
paragraph from validation.txt. usage: python fill_readme.py"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-393492"
res = json.loads((HERE / "control_results.json").read_text())
DESC = [
    ("oracle", "the reference, run live: five verifier runs on the offline oracle artifact (Validation runs)"),
    ("independent", "structurally independent correct method (`mmpp_comparator.py`): 12-state Markov-modulated level, free values and transitions (Baum-Welch, persistence bound), sampled level path"),
    ("ar_level", "second correct alternative (`ar_level_variant.py`): log-AR(1) level, full-grid FFBS"),
    ("exact_variant", "third correct alternative (`exact_variant.py`): the reference without its approximations"),
    ("plain", "Hawkes + hidden Markov-jump level, no bursts (every fast pair an evocation)"),
    ("v393534", "#393534's reference: bursts only after exogenous trades, burst trades exogenous"),
    ("meanfield", "bursts after every primary trade with cause inheritance, Poisson burst size (mean field)"),
    ("noinherit", "exact bursts after every primary trade, burst trades scored exogenous (no cause inheritance)"),
    ("aggregate2", "trades within 2 s merged into one decision (Filimonov-Sornette), Hawkes + level, A = (I + M) B"),
    ("nolevel", "exact burst treatment, no activity level (daily profile only)"),
    ("hourblocks", "exact burst treatment, free level per clock hour"),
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
rows = ["| Control | What it does | Expected | Reward | Failed checks |", "|---|---|---|---|---|"]
for name, desc in DESC:
    if name == "oracle":
        rows.append(f"| `oracle` | {desc} | 1 | 1 | 0 of 27 |")
        continue
    r = res[name]
    assert r["as_expected"], name
    n = r["n_failed"] + r["n_passed"]
    rows.append(f"| `{name}` | {desc} | {r['expected_reward']} | {r['reward']} | {r['n_failed']} of {n} |")
table = "\n".join(rows)
readme = TASK / "README.md"
s = readme.read_text(encoding="utf-8")
s = s.replace("CONTROLS_TABLE", table)
val = HERE / "validation_paragraph.txt"
if val.exists():
    s = s.replace("VALIDATION_RUNS", val.read_text(encoding="utf-8").strip())
readme.write_text(s, encoding="utf-8", newline="\n")
print("controls:", len(rows) - 2, "rows; all as expected")

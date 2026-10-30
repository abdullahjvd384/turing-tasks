"""Fill the README's controls table and validation paragraph from the final-version results
(control_results.json, logs/final). usage: python fill_readme.py"""
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-393534"
L = HERE / "logs" / "final"
R = json.loads((HERE / "control_results.json").read_text())

ROWS = [
    ("independent", "structurally independent correct method (`mmpp_comparator.py`): 12-state Markov-modulated level, free values and transitions (Baum-Welch, persistence bound), sampled level path"),
    ("ar_level", "second correct alternative (`ar_level_variant.py`): log-AR(1) level, full-grid FFBS"),
    ("exact_variant", "third correct alternative (`exact_variant.py`): the reference without its approximations"),
    ("plain", "#381730's method: Hawkes + hidden Markov-jump level, no co-evoked term"),
    ("censor2", "lags of 2 s or less excluded from the responses, stated-kernel correction"),
    ("meanfield", "co-evoked calls in mean field (Poisson numbers, after every exogenous call)"),
    ("nolevel", "exact co-evoked treatment, no activity level (daily profile only)"),
    ("hourblocks", "exact co-evoked treatment, free level per clock hour"),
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
det = (L / "determinism.log").read_text().splitlines()
rewards = [re.search(r"reward (\d+)", l).group(1) for l in det]
secs = [int(re.search(r", (\d+) s,", l).group(1)) for l in det]
lines = ["| `oracle` | the reference, run live: five verifier runs on the offline oracle artifact (Validation runs) | 1 | "
         + ("1" if set(rewards) == {"1"} else "/".join(rewards)) + " | 0 of 27 |"]
for name, what in ROWS:
    r = R[name]
    lines.append(f"| `{name}` | {what} | {r['expected_reward']} | {r['reward']} | {r['n_failed']} of {r['n_failed'] + r['n_passed']} |")
    assert r["as_expected"], name
val = (TASK / "solution" / "evidence" / "validation.txt").read_text()
off = re.search(r"offline oracle: exit (\d+), (\d+) s", val)
ident = "diagnostics.json identical in all five runs: True" in val and "pytest outcomes identical in all five runs: True" in val
errs = re.findall(r"max\|dA\| ([\d.]+)  \|drho\| ([\d.]+)  max\|df\| ([\d.]+)", val)
ea, er, ef = (max(float(e[i]) for e in errs) for i in range(3))
assert off and off.group(1) == "0" and set(rewards) == {"1"} and ident
para = (f"Offline oracle run: the agent image (`docker run --network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`, "
        f"which installs `estimate.py` (sha256 identical to `solution/estimate.py`) and runs it on the three development "
        f"datasets: exit 0, {off.group(2)} s. Five verifier runs on that identical oracle artifact: reward 1 each (27 of 27 "
        f"checks), {min(secs)} to {max(secs)} s per run of six datasets, identical pytest outcomes and byte-identical "
        f"`diagnostics.json` (the reference uses a fixed seed). Its errors on the hidden files: at most {ea:.3f} (matrix "
        f"entry), {er:.3f} (spectral radius), {ef:.3f} (fraction). Reward fault probes: a test module that fails to import, "
        f"the test-session backstop (shortened to 20 s for the probe), SIGTERM and SIGKILL of the verifier during the first "
        f"estimator run all leave `reward.txt = 0`. The exit-path isolation check passes on every path (ok, crash, "
        f"missing and invalid output, timeout).")
readme = (TASK / "README.md").read_text(encoding="utf-8")
readme = readme.replace("CONTROLS_ROWS_TBD", "\n".join(lines)).replace("VALIDATION_TBD", para)
(TASK / "README.md").write_text(readme, encoding="utf-8", newline="\n")
print("\n".join(lines)); print(para)

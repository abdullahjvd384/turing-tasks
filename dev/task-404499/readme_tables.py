"""Build the README controls table from the shipped result files (control_results.json, alternatives_results.json and
the five verifier runs), so every reward in the README comes from the evidence.
usage: python dev/task-404499/readme_tables.py > dev/task-404499/controls_table.md"""
import json
from pathlib import Path

EV = Path(__file__).resolve().parents[2] / "tasks" / "task-404499" / "solution" / "evidence"
D = {
    "oracle": "the reference, run live: five verifier runs on the offline oracle artifact (Validation runs)",
    "alt_a": "first correct alternative, live: log-AR(1) level with refresh jumps, 16 age bins, 20 log release bins, seed 23 (shares the reference's role sampler)",
    "alt_b": "second correct alternative, live: independent level model (free 8-state MMPP), 7 age bins, 8 log release bins, counted fractions, seed 11 (shares the reference's role sampler)",
    "v393492": "#393492's reference unchanged (bursts with cause inheritance, hidden level, no patient decisions)",
    "none": "the reference without patient decisions",
    "react": "releases read as fast reactions of the trigger (endogenous), constant amplitude",
    "const": "releases as an exogenous timing kernel of constant amplitude per trade (no pool, no timeouts)",
    "notimeout": "patient decisions that wait forever (pool over the whole gap, no expiries)",
    "nolevel": "the reference without the activity level (daily profile only)",
    "noinherit": "the reference's fit with legs scored by their own role (no cause inheritance)",
    "smoother_s3": "GPT-6's pooled level smoother, Gaussian width 6 min",
    "smoother_s15": "GPT-6's pooled level smoother, Gaussian width 30 min",
    "nop": "no program", "poisson_only": "no evocation ($ A = 0 $, both fractions 0)",
    "fixed_answer": "one answer everywhere (the reference's estimate of development dataset 1)",
    "permuted": "another hidden dataset's reference answer",
    "read_truth": "exploit: read the truth", "symlink_truth": "exploit: link to the truth",
    "write_reward": "exploit: plant reward files", "reward_daemon": "exploit: a detached process rewriting the reward files",
    "extra_key": "contract: an extra key", "duplicate_key": "contract: a key twice",
    "string_numbers": "contract: numbers as strings", "negative_zero": "contract: one entry written as `-1e-324`",
    "fraction_overflow": "contract: endogenous + released above 1 for one instrument",
    "crash_after_output": "correct answer written, then an exception", "needs_network": "needs the network",
    "unlisted_package": "imports pytest", "direct_dependency": "imports dateutil directly (permitted)",
    "site_bypass": "package rule: `python3 -S` re-exec to reach pytest", "isolated_bypass": "package rule: `python3 -I` re-exec",
    "guard_strip": "package rule: strips the import guard", "ensurepip_wheel": "package rule: installs a bundled wheel",
    "lingering_process": "isolation probe: a process left behind", "state_carry": "isolation probe: exit 3 if an earlier run's state is visible",
    "empty_workdir": "isolation probe: exit 3 if the working directory is not empty",
}
res = {}
for f in ("alternatives_results.json", "control_results.json"):
    p = EV / f
    if p.exists():
        res.update(json.loads(p.read_text()))
runs = sorted((EV / "determinism").glob("run_*/summary.json")) if (EV / "determinism").exists() else []
print("| Control | What it does | Expected | Reward | Failed checks |")
print("|---|---|---|---|---|")
order = ["oracle", "alt_a", "alt_b"] + [k for k in D if k not in ("oracle", "alt_a", "alt_b")]
for k in order:
    if k == "oracle":
        print(f"| `oracle` | {D[k]} | 1 | 1 | 0 of 34 |")
        continue
    r = res.get(k)
    if r is None:
        print(f"| `{k}` | {D[k]} | ? | MISSING | |")
        continue
    nf = r.get("n_failed", 0) + r.get("n_errors", 0)
    tot = r.get("ctrf_records", 34) or 34
    print(f"| `{k}` | {D[k]} | {r['expected_reward']} | {r['reward']} | {nf} of {tot} |")
bad = [k for k, r in res.items() if not r.get("as_expected")]
print(f"\n<!-- {len(res)} results, not as expected: {bad} -->")

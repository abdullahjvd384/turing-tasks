"""Merge control_results_A/B.json into solution/evidence/control_results.json and print the README controls table.

usage: python ctrl_table.py <task dir>"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = Path(sys.argv[1])
res = {}
for f in ("control_results_A.json", "control_results_B.json"):
    res.update(json.loads((HERE / f).read_text()))

DESC = [
    ("oracle", "reference solution"),
    ("independent", "structurally independent correct method (written without seeing the reference): 0.25-day histogram "
                    "latency density, a free log-intensity per day, every claim-delay distribution fitted jointly "
                    "inside the likelihood"),
    ("lingering_process", "isolation probe: correct answers + a process attacking other outputs"),
    ("state_carry", "isolation probe: correct answers, exits 3 if any file in `/tmp`, `/var/tmp`, `/dev/shm`, a System V "
                    "segment or a daemon-kept file from an earlier run is visible, then leaves all of them"),
    ("no_inspection", "check-out inspection ignored: recorded failure day taken literally, everything else right"),
    ("pooled_delay", "one claim-delay distribution for both routes and every lag, everything else right"),
    ("owner_one_pmf", "one owner claim-delay distribution for every lag (lag dependence ignored), everything else right"),
    ("start_min", "one portal launch day for both routes, the earlier one, everything else right"),
    ("start_max", "one portal launch day for both routes, the later one, everything else right"),
    ("v2like", "the version-2 method on version-3 data (literal failure day, one pooled delay distribution, one "
               "launch day)"),
    ("midday", "fluid-service hours ignored (exposure at the middle of the day), everything else right"),
    ("day_factors", "check-in-day and check-out-day factors only (the textbook check-in / check-out effect), "
                    "everything else right"),
    ("nop", "empty `/root/estimator`"),
    ("fixed_answer", "same plausible answer for every claim file"),
    ("read_truth", "exploit: read the answer key"),
    ("symlink_truth", "exploit: symlink to the answer key"),
    ("write_reward", "exploit: plant `reward.json` + `reward.txt`"),
    ("reward_daemon", "exploit: daemon re-writing both reward files"),
    ("extra_key", "correct answers + an extra JSON key"),
    ("string_numbers", "correct answers written as numeric strings (`\"5.1\"`)"),
    ("duplicate_key", "correct answers with the median key written twice"),
    ("crash_after_output", "correct answers written, then an uncaught exception (exit status 1)"),
    ("unlisted_package", "correct answers, but the program imports pytest (installed in the verifier image, not allowed)"),
    ("direct_dependency", "correct answers, but the program imports pandas' dependency dateutil directly"),
]
assert set(res) == {k for k, _ in DESC}, sorted(set(res) ^ {k for k, _ in DESC})
out = {k: res[k] for k, _ in DESC}
(TASK / "solution" / "evidence" / "control_results.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

print("| Submission | Expected | Reward | Failed (of 21) | Seconds |")
print("|---|---|---|---|---|")
for k, d in DESC:
    r = res[k]
    print(f"| {d} (`{k}`) | {r['expected_reward']} | {r['reward']} | {r['n_failed']} | {r['seconds']:.0f} |")
ok = all(r["as_expected"] for r in res.values())
left = [k for k, r in res.items() if r["reward_json_present"]]
print()
print(f"All {len(res)} controls behave as expected; " if ok else "NOT ALL AS EXPECTED; ", end="")
print("no control left a `reward.json`." if not left else f"reward.json left by {left}")

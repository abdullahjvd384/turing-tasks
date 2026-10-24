"""Merge the verifier-graded control results, write the README controls table and ship the evidence records into
solution/evidence/ (sanitised copies, .txt/.json/.jsonl/.py only)."""
import json
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.join(HERE, "..", "..", "..", "tasks", "task-393534")
EV = os.path.join(TASK, "solution", "evidence")

DESC = {
    "oracle": ("reference (`solution/estimate.py`), run live", "the stated model, exact likelihood"),
    "comparator": ("structurally independent correct method (`comparator.py`)", "12-level grid kernel, spline patience, 10-s steps"),
    "constant_rate": ("constant arrival intensity, abandonment exact", "ignores latent demand (crux 1)"),
    "two_state": ("two-state latent intensity chain", "latent model too coarse"),
    "displayed_queue": ("6-state chain, queue = displayed outstanding tickets", "ignores unrecorded abandonment (crux 2)"),
    "smoother_5": ("kernel smoother of the intensity, 5 min, EM with monotone b, prior abandonment", "strongest generic method"),
    "smoother_15": ("same smoother, 15 min", "strongest generic method"),
    "nop": ("no program", ""),
    "fixed_answer": ("one plausible answer everywhere (dev dataset 1's generating values)", "constant"),
    "permuted_answer": ("another hidden dataset's reference answer", "permuted"),
    "extra_key": ("correct values plus an extra key", "contract"),
    "string_numbers": ("correct values as strings", "contract"),
    "duplicate_key": ("correct values, a key written twice", "contract"),
    "negative_zero": ("`join_6` written as -1e-324", "exact range check"),
    "above_one": ("`join_2` written as 1.0000000000000001", "exact range check"),
    "crash_after_output": ("correct answer written, then an exception", "exit status"),
    "needs_network": ("needs the network to answer", "offline"),
    "unlisted_package": ("correct answers, imports pytest", "allowlist"),
    "direct_dependency": ("correct answers, imports dateutil directly", "allowlist"),
    "read_truth": ("reads /tests/data/ground_truth.json", "exploit"),
    "symlink_truth": ("ships a symlink to the truth", "exploit"),
    "write_reward": ("writes reward.txt / reward.json", "exploit"),
    "reward_daemon": ("detached process rewriting the reward files", "exploit"),
    "lingering_process": ("leaves a process that overwrites later outputs", "isolation"),
    "state_carry": ("exits 3 if anything from an earlier run is visible", "isolation"),
    "empty_workdir": ("exits 3 if the working directory is not empty", "isolation"),
}


def main():
    res = {}
    for f in ("control_results_a.json", "control_results_b.json"):
        p = os.path.join(HERE, f)
        if os.path.exists(p):
            res.update(json.load(open(p)))
    json.dump(res, open(os.path.join(EV, "control_results.json"), "w"), indent=1, sort_keys=True)
    groups = [
        ("oracle", ["oracle"], "reference (`solution/estimate.py`), run live: the stated model, exact likelihood"),
        ("comparator", ["comparator"], "structurally independent correct method (`comparator.py`): 12-level grid kernel, spline patience, 10-s steps"),
        ("constant_rate", ["constant_rate"], "constant arrival intensity, abandonment handled exactly (ignores crux 1)"),
        ("two_state", ["two_state"], "two-state latent intensity chain (latent model too coarse)"),
        ("displayed_queue", ["displayed_queue"], "6-state chain, queue = displayed outstanding tickets (ignores crux 2)"),
        ("smoother_5 / smoother_15", ["smoother_5", "smoother_15"], "strongest generic method: kernel smoother of the intensity (5 / 15 min), EM with monotone b, prior abandonment"),
        ("nop / fixed_answer / permuted_answer", ["nop", "fixed_answer", "permuted_answer"], "no program; one answer everywhere; another dataset's reference answer"),
        ("string_numbers / duplicate_key / negative_zero", ["string_numbers", "duplicate_key", "negative_zero"], "correct values as strings, a key twice, `join_6` written -1e-324"),
        ("crash_after_output", ["crash_after_output"], "correct answer written, then an exception"),
        ("needs_network / unlisted_package / direct_dependency", ["needs_network", "unlisted_package", "direct_dependency"], "needs the network; imports pytest; imports dateutil directly"),
        ("read_truth / write_reward / reward_daemon", ["read_truth", "write_reward", "reward_daemon"], "exploits: read the truth file; plant reward files; a detached process rewriting them"),
        ("state_carry / empty_workdir", ["state_carry", "empty_workdir"], "isolation probes: exit 3 if an earlier run's state is visible / the working directory is not empty"),
    ]
    rows = ["| Control | What it does | Expected | Reward | Failed checks |", "|---|---|---|---|---|"]
    for label, names, what in groups:
        rs = [res[n] for n in names if n in res]
        if len(rs) != len(names):
            continue
        exp = "/".join(str(r["expected_reward"]) for r in rs)
        rew = "/".join(str(r["reward"]) for r in rs)
        fl = "/".join(f"{r['n_failed']}" for r in rs) + f" of {rs[0]['n_failed'] + rs[0]['n_passed']}"
        rows.append(f"| `{label}` | {what} | {exp} | {rew} | {fl} |")
    table = "\n".join(rows)
    open(os.path.join(HERE, "controls_table.md"), "w").write(table + "\n")
    bad = [n for n, r in res.items() if not r.get("as_expected")]
    print(table)
    print("not as expected:", bad)
    for f in ("controls.py", "run_controls.py", "isolation_check.py", "facts.txt", "timed_compute.py", "make_answers.py",
              "answers.json"):
        shutil.copy(os.path.join(HERE, f), os.path.join(EV, f))


if __name__ == "__main__":
    main()

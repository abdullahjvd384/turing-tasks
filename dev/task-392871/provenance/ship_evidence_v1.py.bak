"""Copy the evidence records the README cites into tasks/task-392871/solution/evidence/ (shipped with
the upload; agents never see solution/) and the generator into tests/generate_data.py. Text that
points into the author's repository is refused, so the shipped copies are self-contained. Re-run
after every calibration / control / Harbor update.

usage: python ship_evidence.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-392871"
DEST = TASK / "solution" / "evidence"
FILES = ["calibration_table.md", "calibration_runs.jsonl", "calibration_traps.jsonl", "control_results.json",
         "runs.md", "isolation_check.py",
         "identifiability.py", "edge_check.py", "growth_bounds.py",
         "profile_day_effects.py", "profile_mle.py", "profile_ridge_h6.py", "profile_summary.py"]
# run logs shipped under a record name: {source under this directory: shipped name}
LOGS = {"logs/isolation_check.log": "isolation_check.txt", "logs/identifiability.log": "identifiability.txt",
        "logs/identifiability_edge.log": "identifiability_edge.txt",
        "logs/identifiability_restrictions.log": "identifiability_restrictions.txt",
        "logs/identifiability_unimodal_slope_only.log": "identifiability_unimodal_slope_only.txt",
        "logs/growth_bounds.log": "growth_bounds.txt",
        **{f"logs/profile_hidden_{k}.jsonl": f"profile_hidden_{k}.jsonl" for k in range(1, 7)},
        "logs/profile_ridge_hidden_6.jsonl": "profile_ridge_hidden_6.jsonl",
        "logs/profile_summary.log": "profile_summary.txt",
        "logs/controls_real_errors.log": "controls_real_errors.txt"}
# Turing's script validation accepts only code or data extensions in solution/ (.md is refused;
# L2 review #459298, 2026-10-17), so the Markdown records are shipped as .txt with the same content.
MD_STEMS = [n[:-3] for n in FILES if n.endswith(".md")]


def shipped_name(name):
    return name[:-3] + ".txt" if name.endswith(".md") else name


INDEX = """# Evidence records

These files are the raw records behind the README's Verification section. They are shipped with the
solution for reviewers; agents never see `solution/`.

| File | What it records |
|---|---|
| `calibration_table.txt` | Per-estimator error summaries and pass rates at the stated tolerances, and the tolerance rule |
| `calibration_runs.jsonl` | One row per (parameter set, replicate): the reference's and the positive variants' estimates and that replicate's truth; the tolerance rule uses the 51 hidden-set rows, the development-set rows are extra |
| `calibration_traps.jsonl` | The same for the trap controls (the mistakes the task is built to catch) |
| `control_results.json` | Every control graded by the real verifier image: reward, failed checks, runtime, whether a `reward.json` was left |
| `runs.txt` | Harbor oracle x5, nop, the offline (no-network) oracle run and the generator reproduction check |
| `isolation_check.py`, `isolation_check.txt` | The verifier's run isolation on every exit path (ok, crash, no output, invalid JSON, timeout): the probe leaves files in /tmp, /var/tmp and /dev/shm, a System V segment, a same-group child ignoring SIGTERM and a detached process; processes, files anywhere and IPC objects of the runner are audited after each run |
| `identifiability.py`, `identifiability.txt`, `identifiability_restrictions.txt`, `edge_check.py`, `identifiability_edge.txt`, `identifiability_unimodal_slope_only.txt` | The disclosed restrictions hold on every generated claim file; exact mixed-integer worst case of the quantile gap between two latency densities with identical daily-failure probabilities (none, unimodal + slope only, all three restrictions; medians below 2 days in the edge check) |
| `profile_day_effects.py`, `profile_mle.py`, `profile_ridge_h6.py`, `profile_summary.py`, `profile_hidden_*.jsonl`, `profile_ridge_hidden_6.jsonl`, `profile_summary.txt` | Finite-sample identifiability on the six graded files: the reference refitted with the check-in and check-out factors fixed on a grid (plus the free maximum-likelihood pair and the hidden_6 ridge), the profile objective and the quantile errors of every pair |
| `controls_real_errors.txt` | The accuracy controls' errors on the six real hidden claim files (control code run without the time limit) |
| `growth_bounds.py`, `growth_bounds.txt` | The stated exposure-intensity restrictions (log-growth rate in [-0.1, +0.3] per day, change at most 0.15 per day within seven days) hold on every generated claim file |
"""


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        text = (HERE / name).read_text(encoding="utf-8")
        for bad in ("dev/task-", "authoring/", ".calib_tmp", "docs/", "C:/Users", "inc_trials"):
            assert bad not in text, f"{name} still references {bad}"
        if name.endswith(".json"):
            json.loads(text)                                  # must stay valid JSON
        if name.endswith(".jsonl"):
            for line in text.splitlines():
                json.loads(line)
        for stem in MD_STEMS:                                 # references between shipped records
            text = text.replace(f"{stem}.md", f"{stem}.txt")
        (DEST / shipped_name(name)).write_text(text, encoding="utf-8", newline="\n")
    for src, dst in LOGS.items():
        (DEST / dst).write_text((HERE / src).read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    (DEST / "README.txt").write_text(INDEX, encoding="utf-8", newline="\n")
    for stale in DEST.glob("*.md"):                           # earlier uploads shipped .md copies
        stale.unlink()
    print(f"shipped {len(FILES) + len(LOGS) + 1} files to {DEST}")
    # the seeded generator is the reviewable, independent source of tests/data/ground_truth.json
    gen = (HERE.parent / "provenance" / "generate_data.py").read_text(encoding="utf-8")
    (TASK / "tests" / "generate_data.py").write_text(gen, encoding="utf-8", newline="\n")
    print("shipped the generator to tests/generate_data.py")


if __name__ == "__main__":
    main()

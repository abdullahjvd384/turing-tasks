"""Copy the evidence records the README cites into tasks/task-381775/solution/evidence/ (shipped with
the upload; agents never see solution/) and the generator into tests/generate_data.py. Text that
points into the author's repository is refused, so the shipped copies are self-contained. Re-run
after every calibration / control / Harbor / blind-trial update.

usage: python ship_evidence.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-381775"
DEST = TASK / "solution" / "evidence"
FILES = ["calibration_table.md", "calibration_runs.jsonl", "calibration_runs_variants.jsonl", "calibration_traps.jsonl", "control_results.json",
         "runs.md", "blind_trials.md", "g_bounds.md", "isolation_check.py", "logpoly_comparator.py",
         "calibration_logpoly.jsonl"]
# run logs shipped under a record name: {source under this directory: shipped name}
LOGS = {"logs/isolation_check.log": "isolation_check.txt"}

INDEX = """# Evidence records

These files are the raw records behind the README's Verification section. They are shipped with the
solution for reviewers; agents never see `solution/`.

| File | What it records |
|---|---|
| `calibration_table.txt` | Per-estimator error summaries and pass rates at the stated tolerances, and the tolerance rule |
| `calibration_runs.jsonl` | One row per (hidden parameter set, replicate): the reference's estimate, runtime and that replicate's truth (120 rows) |
| `calibration_runs_variants.jsonl` | The positive variants and the free-G variant, 6 replicates per hidden set |
| `logpoly_comparator.py` | The structurally independent correct method (log-polynomial G, normal-CDF transitions of p, numerical Z(s)), written separately from the reference |
| `calibration_logpoly.jsonl` | Its calibration: 3 replicates per hidden set, same seeds as the reference's first 3 (18 rows) |
| `calibration_traps.jsonl` | The same for the trap controls (the mistakes the task is built to catch) |
| `control_results.json` | Every control graded by the real verifier image: reward, failed checks, runtime, whether a `reward.json` was left |
| `runs.txt` | Harbor oracle x5, nop, the offline (no-network) oracle run and the generator reproduction check |
| `blind_trials.txt` | Blind agent trials: protocol, approach, reward and errors on the hidden literatures |
| `isolation_check.py`, `isolation_check.txt` | The verifier's run isolation on every exit path (ok, crash, no output, invalid JSON, timeout): a probe leaves files in /tmp, /var/tmp and /dev/shm, a System V segment, a same-group child ignoring SIGTERM and a detached process; processes, files anywhere and IPC objects of the runner are audited after each run |
| `g_bounds.txt` | The stated restriction on $ G $ (standard deviation, mass outside $ [-3, 3] $), checked exactly for every literature |
"""


# Turing's script validation accepts only code or data extensions in solution/ (.md is refused,
# 2026-10-16), so the Markdown records are shipped as .txt with the same content.
MD_STEMS = [n[:-3] for n in FILES if n.endswith(".md")]


def shipped_name(name):
    return name[:-3] + ".txt" if name.endswith(".md") else name


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        text = (HERE / name).read_text(encoding="utf-8")
        for bad in ("dev/task-", "authoring/", ".calib_tmp", "docs/", "C:/Users", "selpub_trials", "reports/", "research_notes"):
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
    print(f"shipped {len(FILES) + 1} files to {DEST}")
    # the seeded generator is the reviewable, independent source of tests/data/ground_truth.json
    gen = (HERE.parent / "provenance" / "generate_data.py").read_text(encoding="utf-8")
    (TASK / "tests" / "generate_data.py").write_text(gen, encoding="utf-8", newline="\n")
    print("shipped the generator to tests/generate_data.py")


if __name__ == "__main__":
    main()

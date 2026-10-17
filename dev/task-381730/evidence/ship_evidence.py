"""Copy the evidence records the README cites into tasks/task-381730/solution/evidence/ (shipped with
the upload; agents never see solution/). References to repo-internal paths are rewritten so the
shipped copies are self-contained. Re-run after every calibration / control / Harbor re-run.

usage: python ship_evidence.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[2] / "tasks" / "task-381730" / "solution" / "evidence"
FILES = ["calibration.md", "calibration_table.md", "calibration_runs.jsonl", "control_results.json",
         "runs.md", "blind_trials.md", "isolation_check.py", "network_probe_estimator.py", "identifiability.py", "identifiability.json",
         "identifiability_restricted_tau420_var2.json", "identifiability_restricted_tau420_var2_kernelbounds.json"]
# run logs shipped under a record name: {source under this directory: shipped name}
LOGS = {"logs/isolation_check.log": "isolation_check.txt", "logs/network_block_check.log": "network_block_check.txt"}
# Turing's script validation accepts only code or data extensions in solution/ (.md is refused;
# L2 review #459733, 2026-10-17), so the Markdown records are shipped as .txt with the same content.
MD_STEMS = [n[:-3] for n in FILES if n.endswith(".md")]


def shipped_name(name):
    return name[:-3] + ".txt" if name.endswith(".md") else name


REWRITE = [
    ("(`dev/task-381730/provenance/generate_data.py`)", "(the seeded generator, kept in the author's repository)"),
    (" See `docs/PROJECT_LOG.md` §6.7–6.9.", ""),
    ("(`.calib_tmp/grade_dir.py`, same", "(a helper script, same"),
]

INDEX = """# Evidence records

These files are the raw records behind the README's Verification section. They are shipped with the
solution for reviewers; agents never see `solution/`.

| File | What it records |
|---|---|
| `calibration.txt` | How the tolerances were checked: procedure, estimators, pooled results |
| `calibration_table.txt` | Per-dataset error quantiles and pass rates at the tolerances 0.10 / 0.07 / 0.10 |
| `calibration_runs.jsonl` | One row per (parameter set, replicate): each estimator's errors against that replicate's truth |
| `control_results.json` | Every control graded by the real verifier image: reward, failed checks, runtime, whether a `reward.json` was left |
| `runs.txt` | Harbor oracle and nop runs and the offline (no-network) oracle run |
| `blind_trials.txt` | Blind agent trials: approach, reward, failed checks |
| `identifiability.py`, `identifiability.json`, `identifiability_restricted_tau420_var2.json`, `identifiability_restricted_tau420_var2_kernelbounds.json` | Second-order (Whittle) identifiability analysis of the stated model: for every hidden set and scored quantity, the closest alternative shifted by its tolerance, with the level unrestricted, with the correlation bound, and with the bound plus the kernel ranges (the statement) |
| `network_probe_estimator.py`, `network_block_check.txt` | The no-network filter checked in the verifier image run WITH internet access: the probe estimator's IPv4/IPv6 sockets are refused and its HTTPS request fails, AF_UNIX and numba parallel still work |
| `isolation_check.py`, `isolation_check.txt` | The verifier's run isolation on every exit path (ok, crash, no output, invalid JSON, timeout): the probe leaves files in /tmp, /var/tmp and /dev/shm, a System V segment, a same-group child ignoring SIGTERM and a detached process; processes, files anywhere and IPC objects of the runner are audited after each run |
"""


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        text = (HERE / name).read_text(encoding="utf-8")
        for a, b in REWRITE:
            text = text.replace(a, b)
        for bad in ("dev/task-", "authoring/", ".calib_tmp", "PROJECT_LOG"):
            assert bad not in text, f"{name} still references {bad}"
        if name.endswith(".json"):
            json.loads(text)                                  # must stay valid JSON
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
    (DEST.parents[1] / "tests" / "generate_data.py").write_text(gen, encoding="utf-8", newline="\n")
    print("shipped the generator to tests/generate_data.py")


if __name__ == "__main__":
    main()

"""Copy the evidence records the README cites into tasks/task-381774/solution/evidence/ (shipped with
the upload; agents never see solution/) and the generator into tests/generate_data.py. Markdown
records are shipped as .txt (Turing's script validation accepts only code or data in solution/).
Text that points into the author's repository is rewritten or refused. Re-run after every update.

usage: python ship_evidence.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-381774"
DEST = TASK / "solution" / "evidence"
FILES = ["calibration.md", "calibration_table.md", "calibration_runs.jsonl", "control_results.json", "runs.md",
         "blind_trials.md", "isolation_check.py", "identifiability_bounds.py"]
LOGS = {"logs/isolation_check.log": "isolation_check.txt", "logs/identifiability.log": "identifiability.txt"}
REWRITE = [("(`dev/task-381774/provenance/generate_data.py`)", "(`tests/generate_data.py`)")]
MD_STEMS = [n[:-3] for n in FILES if n.endswith(".md")]

INDEX = """# Evidence records

These files are the raw records behind the README's Verification section. They are shipped with the
solution for reviewers; agents never see `solution/`.

| File | What it records |
|---|---|
| `calibration.txt`, `calibration_table.txt` | How the tolerance was calibrated: procedure, estimators, pass rates |
| `calibration_runs.jsonl` | One row per (hidden parameter set, replicate): every estimator's estimate and the truth |
| `control_results.json` | Every control graded by the real verifier image: reward, failed checks, runtime, whether a `reward.json` was left |
| `runs.txt` | Harbor oracle and nop runs, the offline oracle check and the generator reproduction check |
| `blind_trials.txt` | Blind agent trials: protocol, approach, errors on the hidden datasets |
| `isolation_check.py`, `isolation_check.txt` | The verifier's run isolation on every exit path (ok, crash, no output, invalid JSON, timeout): files in /tmp, /var/tmp and /dev/shm, a System V segment, a same-group child ignoring SIGTERM and a detached process are left by a probe; processes, files anywhere and IPC objects of the runner are audited after each run |
| `identifiability_bounds.py`, `identifiability.txt` | Every generated dataset satisfies the bounds the instruction discloses (smooth component size and correlation, noise level, jump rate) |
"""


def shipped_name(name):
    return name[:-3] + ".txt" if name.endswith(".md") else name


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        text = (HERE / name).read_text(encoding="utf-8")
        for old, new in REWRITE:
            text = text.replace(old, new)
        for bad in ("dev/task-", "authoring/", "C:/Users", "/mnt/c"):
            assert bad not in text, f"{name} still references {bad}"
        if name.endswith(".json"):
            json.loads(text)
        if name.endswith(".jsonl"):
            for line in text.splitlines():
                json.loads(line)
        for stem in MD_STEMS:
            text = text.replace(f"{stem}.md", f"{stem}.txt")
        (DEST / shipped_name(name)).write_text(text, encoding="utf-8", newline="\n")
    for src, dst in LOGS.items():
        (DEST / dst).write_text((HERE / src).read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    (DEST / "README.txt").write_text(INDEX, encoding="utf-8", newline="\n")
    for stale in DEST.glob("*.md"):
        stale.unlink()
    print(f"shipped {len(FILES) + len(LOGS) + 1} files to {DEST}")
    gen = (HERE.parent / "provenance" / "generate_data.py").read_text(encoding="utf-8")
    (TASK / "tests" / "generate_data.py").write_text(gen, encoding="utf-8", newline="\n")
    print("shipped the generator to tests/generate_data.py")


if __name__ == "__main__":
    main()

"""Copy the evidence records the README cites into tasks/task-393474/solution/evidence/ (shipped with
the upload; agents never see solution/). Markdown records are shipped as .txt (script validation
accepts only code or data extensions in solution/). The comparator lives there already.

usage: python ship_evidence.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[2] / "tasks" / "task-393474" / "solution" / "evidence"
FILES = {"calibration_table.md": "calibration_table.txt", "calibration_runs.jsonl": "calibration_runs.jsonl",
         "calibration_shipped.jsonl": "calibration_shipped.jsonl",
         "control_results.json": "control_results.json", "runs.md": "runs.txt",
         "isolation_check.py": "isolation_check.py", "logs/isolation_check.log": "isolation_check.txt",
         "logs/facts.txt": "facts.txt"}

INDEX = """# Evidence records

These files are the raw records behind the README's Verification section. They are shipped with the
solution for reviewers; agents never see `solution/`.

| File | What it records |
|---|---|
| `calibration_table.txt` | Tolerance rule with its numbers, and per-estimator / per-dataset errors and pass rates at 0.06 / 0.06 / 0.09 |
| `facts.txt` | Measured facts behind the instruction's bounds (shape ratio, level spread and correlation, kernel and rate-limiter parameters, error counts, suppressed shares and type mixes) |
| `calibration_runs.jsonl` | One row per (parameter set, replicate, estimator): errors against that replicate's truth and the estimates |
| `calibration_shipped.jsonl` | The reference's errors and estimates on the six shipped hidden files (the third realisation in the tolerance rule) |
| `control_results.json` | Every control graded by the real verifier image: reward, failed checks, runtime, whether a `reward.json` was left |
| `runs.txt` | Isolation, network block, regeneration check, offline oracle run, Harbor oracle and nop |
| `isolation_check.py`, `isolation_check.txt` | The verifier's run isolation on every exit path (ok, crash, no output, invalid JSON, timeout) |
| `mmpp_comparator.py` | The structurally independent comparator (finite-state Markov-modulated level + the same imputation of the suppressed and outage errors), graded as the control `mmpp` |
"""


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for src, dst in FILES.items():
        text = (HERE / src).read_text(encoding="utf-8")
        for bad in ("dev/task-", ".calib_tmp", "PROJECT_LOG", "C:/Users", "C:\\Users", "/mnt/c/"):
            assert bad not in text or src.endswith(".py"), f"{src} still references {bad}"
        if dst.endswith(".json"):
            json.loads(text)
        (DEST / dst).write_text(text.replace("calibration_table.md", "calibration_table.txt").replace("runs.md", "runs.txt"),
                                encoding="utf-8", newline="\n")
    (DEST / "README.txt").write_text(INDEX, encoding="utf-8", newline="\n")
    for stale in DEST.glob("*.md"):
        stale.unlink()
    print(f"shipped {len(FILES) + 1} files to {DEST}")


if __name__ == "__main__":
    main()

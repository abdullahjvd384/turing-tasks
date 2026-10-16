"""Copy the evidence records the README cites into tasks/task-390027/solution/evidence/ (shipped with
the upload; agents never see solution/). Re-run after every calibration / control / Harbor re-run.
The generator's master copy is tests/generate_data.py itself (the reviewable source of the truth).

usage: python ship_evidence.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[2] / "tasks" / "task-390027" / "solution" / "evidence"
FILES = ["calibration.md", "calibration_table.md", "calibration_runs.jsonl", "control_results.json", "runs.md", "level_bounds.md"]

INDEX = """# Evidence records

These files are the raw records behind the README's Verification section. They are shipped with the
solution for reviewers; agents never see `solution/`.

| File | What it records |
|---|---|
| `calibration.md` | How the tolerances were checked: procedure, estimators, pooled results |
| `calibration_table.md` | Per-dataset error quantiles and pass rates at the tolerances 0.10 / 0.07 / 0.10 |
| `calibration_runs.jsonl` | One row per (parameter set, replicate): each estimator's errors against that replicate's truth |
| `control_results.json` | Every control graded by the real verifier image: reward, failed checks, runtime, whether a `reward.json` was left |
| `runs.md` | Harbor oracle ×5, nop, the offline (no-network) oracle run and the regeneration check |
| `level_bounds.md` | The disclosed activity-level bounds checked on all nine datasets, with the kernel timescale |
"""


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        text = (HERE / name).read_text(encoding="utf-8")
        for bad in ("dev/task-", "authoring/", ".calib_tmp", "PROJECT_LOG", "C:/Users", "/mnt/c/"):
            assert bad not in text, f"{name} still references {bad}"
        if name.endswith(".json"):
            json.loads(text)                                  # must stay valid JSON
        (DEST / name).write_text(text, encoding="utf-8", newline="\n")
    (DEST / "README.md").write_text(INDEX, encoding="utf-8", newline="\n")
    print(f"shipped {len(FILES) + 1} files to {DEST}")


if __name__ == "__main__":
    main()

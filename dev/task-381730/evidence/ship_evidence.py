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
         "runs.md", "blind_trials.md"]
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
| `calibration.md` | How the tolerances were checked: procedure, estimators, pooled results |
| `calibration_table.md` | Per-dataset error quantiles and pass rates at the tolerances 0.10 / 0.07 / 0.10 |
| `calibration_runs.jsonl` | One row per (parameter set, replicate): each estimator's errors against that replicate's truth |
| `control_results.json` | Every control graded by the real verifier image: reward, failed checks, runtime, whether a `reward.json` was left |
| `runs.md` | Harbor oracle ×5, nop and the offline (no-network) oracle run |
| `blind_trials.md` | Blind agent trials: approach, reward, failed checks |
"""


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        text = (HERE / name).read_text(encoding="utf-8")
        for a, b in REWRITE:
            text = text.replace(a, b)
        for bad in ("dev/task-", "authoring/", ".calib_tmp", "docs/PROJECT_LOG"):
            assert bad not in text, f"{name} still references {bad}"
        if name.endswith(".json"):
            json.loads(text)                                  # must stay valid JSON
        (DEST / name).write_text(text, encoding="utf-8", newline="\n")
    (DEST / "README.md").write_text(INDEX, encoding="utf-8", newline="\n")
    print(f"shipped {len(FILES) + 1} files to {DEST}")
    # the seeded generator is the reviewable, independent source of tests/data/ground_truth.json
    gen = (HERE.parent / "provenance" / "generate_data.py").read_text(encoding="utf-8")
    (DEST.parents[1] / "tests" / "generate_data.py").write_text(gen, encoding="utf-8", newline="\n")
    print("shipped the generator to tests/generate_data.py")


if __name__ == "__main__":
    main()

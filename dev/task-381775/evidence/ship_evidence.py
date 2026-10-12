"""Copy the evidence records the README cites into tasks/task-381775/solution/evidence/ (shipped with the
upload; agents never see solution/). Text that points into the author's repository is refused, so the
shipped copies are self-contained. Re-run after every calibration / control / Harbor / blind-trial update.

usage: python ship_evidence.py
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-381775"
DEST = TASK / "solution" / "evidence"
FILES = ["calibration_table.md", "calibration_runs.jsonl", "control_results.json", "runs.md", "blind_trials.md"]

INDEX = """# Evidence records

These files are the raw records behind the README's Verification section. They are shipped with the
solution for reviewers; agents never see `solution/`.

| File | What it records |
|---|---|
| `calibration_table.md` | Per-estimator error summaries and pass rates at the stated tolerances, and the tolerance rule |
| `calibration_runs.jsonl` | One row per (hidden parameter set, replicate, estimator): the estimate's errors and that replicate's truth |
| `control_results.json` | Every control graded by the real verifier image: reward, failed checks, runtime, whether a `reward.json` was left |
| `runs.md` | Harbor oracle x5, nop, the offline (no-network) oracle run, the reference on the hidden sites and the generator reproduction check |
| `blind_trials.md` | Blind agent trials: protocol, approach, reward and errors on the hidden sites |
"""


def main():
    table = subprocess.run([sys.executable, str(HERE / "calibration_table.py")], capture_output=True, text=True,
                           encoding="utf-8")
    if table.returncode != 0:
        sys.exit(table.stdout + table.stderr)
    (HERE / "calibration_table.md").write_text(table.stdout, encoding="utf-8", newline="\n")
    DEST.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        text = (HERE / name).read_text(encoding="utf-8")
        for bad in ("dev/task-", "authoring/", ".calib_tmp", "docs/", "C:/Users", "ps_trials", "/mnt/c"):
            assert bad not in text, f"{name} still references {bad}"
        if name.endswith(".json"):
            json.loads(text)                                  # must stay valid JSON
        if name.endswith(".jsonl"):
            for line in text.splitlines():
                json.loads(line)
        (DEST / name).write_text(text, encoding="utf-8", newline="\n")
    (DEST / "README.md").write_text(INDEX, encoding="utf-8", newline="\n")
    print(f"shipped {len(FILES) + 1} files to {DEST}")
    gen = (HERE.parent / "provenance" / "generate_data.py").read_text(encoding="utf-8")
    assert (TASK / "tests" / "generate_data.py").read_text(encoding="utf-8") == gen, "tests/generate_data.py is stale"


if __name__ == "__main__":
    main()

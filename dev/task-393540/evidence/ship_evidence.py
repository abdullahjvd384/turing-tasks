"""Copy the evidence records the README cites into tasks/task-393540/solution/evidence/ (shipped with
the upload; agents never see solution/). Markdown records are shipped as .txt (script validation
accepts only code or data extensions in solution/). The comparator lives there already.

usage: python ship_evidence.py
"""
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[2] / "tasks" / "task-393540" / "solution" / "evidence"
FILES = {"calibration_table.md": "calibration_table.txt", "calibration_runs.jsonl": "calibration_runs.jsonl",
         "control_results_v11.json": "control_results.json", "runs.md": "runs.txt",
         "logs/v11/isolation_check.log": "isolation_check.txt", "logs/facts.txt": "facts.txt",
         "logs/v11/premise_facts.txt": "premise_facts.txt",
         "logs/v11/alternatives_and_runs.txt": "alternatives_and_runs.txt",
         "logs/v11/fault_probes.log": "fault_probes.txt",
         "logs/v11/offline_oracle.log": "offline_oracle.txt",
         "logs/v11/host_load_timeouts.txt": "host_load_timeouts.txt"}
RUN_FILES = ("reward.txt", "ctrf.json", "diagnostics.json")
SCRIPTS = ("controls.py", "run_controls.py", "final_validation.sh", "compare_runs.py", "premise_facts.py", "facts.py",
           "calibrate.py", "probe_readonly.py")

INDEX = """# Evidence records

These files are the raw records behind the README's Verification section. They are shipped with the
solution for reviewers; agents never see `solution/`.

| File | What it records |
|---|---|
| `calibration_table.txt` | Tolerance rule with its numbers, and per-estimator / per-dataset errors and pass rates at 0.12 / 0.09 / 0.12 |
| `calibration_runs.jsonl` | One row per (parameter set, replicate, estimator): errors against that replicate's truth and the estimates |
| `facts.txt`, `premise_facts.txt` | Measured facts behind the instruction's bounds and the README's Physical premise table and approximations |
| `control_results.json` | Every control graded by the final verifier image: reward, failed checks, CTRF record counts, runtime, whether a `reward.json` was left |
| `alternatives_and_runs.txt` | The five verifier runs on the identical oracle artifact, the reference's errors, the two correct alternatives and their distance from the reference |
| `determinism/run_1` ... `run_5` | Raw `reward.txt`, `ctrf.json` and `diagnostics.json` of those five runs |
| `offline_oracle.txt` | Offline oracle run: agent image, no network, `solve.sh`, exit status, artifact hash |
| `fault_probes.txt` | The reward file after a collection error, the time bound, `SIGTERM` and `SIGKILL` |
| `host_load_timeouts.txt` | Earlier batch of verifier runs on an oversubscribed host, in which runs exceeded the 600-s limit |
| `isolation_check.txt` | `tests/isolation_check.py` on every exit path (ok, crash, no output, invalid JSON, timeout) |
| `runs.txt` | Earlier run records, on the earlier verifier |
| `mmpp_comparator.py`, `finer_grid_variant.py` | The two correct alternatives, graded as the controls `mmpp` and `finer_grid` |
| `scripts/` | The scripts that produced the controls, the comparison and the facts |
"""


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for stale in ("isolation_check.py",):
        (DEST / stale).unlink(missing_ok=True)
    for src, dst in FILES.items():
        text = (HERE / src).read_text(encoding="utf-8").replace("\0", "")
        for bad in ("dev/task-", ".calib_tmp", "PROJECT_LOG", "C:/Users", "C:\\Users", "/mnt/c/"):
            assert bad not in text, f"{src} still references {bad}"
        if dst.endswith(".json"):
            json.loads(text)
        (DEST / dst).write_text(text.replace("calibration_table.md", "calibration_table.txt").replace("runs.md", "runs.txt"),
                                encoding="utf-8", newline="\n")
    for r in range(1, 6):
        d = DEST / "determinism" / f"run_{r}"
        d.mkdir(parents=True, exist_ok=True)
        for f in RUN_FILES:
            shutil.copy(HERE / "logs" / "v11" / f"det_{r}" / f, d / f)
    (DEST / "scripts").mkdir(exist_ok=True)
    for f in SCRIPTS:
        text = (HERE / f).read_text(encoding="utf-8").replace("/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks", "$REPO")
        assert "abdul" not in text, f
        (DEST / "scripts" / f).write_text(text, encoding="utf-8", newline="\n")
    (DEST / "README.txt").write_text(INDEX, encoding="utf-8", newline="\n")
    for stale in DEST.rglob("*.md"):
        stale.unlink()
    print(f"shipped to {DEST}")


if __name__ == "__main__":
    main()

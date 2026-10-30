"""Copy the evidence records the README cites into tasks/task-393448/solution/evidence/ (shipped with
the upload; agents never see solution/). Markdown records are shipped as .txt (script validation
accepts only code or data extensions in solution/). The comparator lives there already.

usage: python ship_evidence.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[2] / "tasks" / "task-393448" / "solution" / "evidence"
FILES = {"calibration_table.md": "calibration_table.txt", "calibration_runs.jsonl": "calibration_runs.jsonl",
         "control_results.json": "control_results.json", "runs.md": "runs.txt",
         "isolation_check.py": "isolation_check.py", "logs/v11/isolation_check.log": "isolation_check.txt",
         "logs/facts.txt": "facts.txt", "logs/v11/outage_facts.txt": "outage_facts.txt",
         "logs/v11/final_validation.txt": "final_validation.txt"}

INDEX = """# Evidence records

These files are the raw records behind the README's Verification section. They are shipped with the
solution for reviewers; agents never see `solution/`.

| File | What it records |
|---|---|
| `calibration_table.txt` | Tolerance rule with its numbers, and per-estimator / per-dataset errors and pass rates at 0.11 / 0.13 / 0.13 |
| `facts.txt` | Measured facts behind the instruction's bounds (shape ratio, level spread and correlation, kernel and lockout values, alarm counts, suppressed shares) |
| `calibration_runs.jsonl` | One row per (parameter set, replicate, estimator): errors against that replicate's truth and the estimates |
| `control_results.json` | Every control graded by the real verifier image: reward, failed checks, runtime, whether a `reward.json` was left |
| `runs.txt` | Run records: calibration, reference on the hidden sets, sampler check, determinism, isolation, regeneration, Harbor oracle and nop |
| `isolation_check.py`, `isolation_check.txt` | The verifier's run isolation on every exit path (ok, crash, no output, invalid JSON, timeout) |
| `final_validation.txt` | Final-version validation (2026-10-30): offline oracle run, five verifier runs on the identical oracle artifact (rewards, CTRF outcomes and `diagnostics.json` compared), the two correct alternatives with their per-set errors and differences from the reference, reward fault probes |
| `outage_facts.txt` | Generator parent labels: outage time share, alarms in outages, recorded alarms with an outage or suppressed parent, largest fraction shift if outage children were read as background |
| `determinism/run_{1..5}/` | The five verifier runs on the identical oracle artifact: `diagnostics.json` (every submitted value and its errors, per hidden set), `ctrf.json`, the pytest `-rA` output and the reward |
| `scripts/` | The scripts that produced the controls (`controls.py`, `run_controls.py`, `smoother_core.py`), the facts (`facts.py`, `outage_facts.py`) and `final_validation.txt` (`summarize_final.py`); paths are relative to the authoring tree |
| `full_imputation_variant.py` | Second correct alternative: the reference with the outage alarms imputed as well, graded as the control `full_imputation` |
| `mmpp_comparator.py` | The structurally independent comparator (finite-state Markov-modulated level + the same imputation of the alarms suppressed by the lockouts), graded as the control `mmpp` |
"""


# scripts that produced the controls and the facts (dev-tree relative paths; shipped for audit)
SCRIPTS = ["controls.py", "run_controls.py", "smoother_core.py", "outage_facts.py", "facts.py", "summarize_final.py"]
# raw intermediates of the five verifier runs on the identical oracle artifact
DET_FILES = ["diagnostics.json", "ctrf.json", "pytest_stdout.txt", "reward.txt"]


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    import shutil
    for sub in ("scripts", "determinism"):
        shutil.rmtree(DEST / sub, ignore_errors=True)
    (DEST / "scripts").mkdir()
    for name in SCRIPTS:
        text = (HERE / name).read_text(encoding="utf-8")
        for bad in ("C:/Users", "C:\\Users", "/mnt/c/", "abdul"):
            assert bad not in text, f"{name} references {bad}"
        (DEST / "scripts" / name).write_text(text, encoding="utf-8", newline="\n")
    for r in range(1, 6):
        (DEST / "determinism" / f"run_{r}").mkdir(parents=True)
        for name in DET_FILES:
            text = (HERE / "logs" / "v11" / f"det_{r}" / name).read_text(encoding="utf-8")
            for bad in ("/mnt/c/", "abdul", "C:\\Users"):
                assert bad not in text, f"det_{r}/{name} references {bad}"
            (DEST / "determinism" / f"run_{r}" / name).write_text(text, encoding="utf-8", newline="\n")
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

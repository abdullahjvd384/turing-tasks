"""Copy the evidence records the README cites into tasks/task-392762/solution/evidence/ (shipped with
the upload; agents never see solution/). Re-run after every calibration / control / Harbor re-run.
The generator's master copy is tests/generate_data.py itself (the reviewable source of the truth).

Turing's script validation accepts only code or data extensions in solution/ (.md is refused;
L2 review #459733 of #381730, 2026-10-17), so the Markdown records are shipped as .txt.

usage: python ship_evidence.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEST = HERE.parents[2] / "tasks" / "task-392762" / "solution" / "evidence"
FILES = ["calibration_table.md", "summarize_cascade.py", "calibration_runs.jsonl", "control_results.json", "runs.md", "level_bounds.md",
         "isolation_check.py", "network_probe_estimator.py", "identifiability.py", "ident_kernelbounds.py", "identifiability.json",
         "mmpp_comparator.py"]
# run logs shipped under a record name: {source under this directory: shipped name}
LOGS = {"logs/isolation_check.log": "isolation_check.txt", "logs/network_block_check.log": "network_block_check.txt"}
MD_STEMS = [n[:-3] for n in FILES if n.endswith(".md")]

INDEX = """# Evidence records

These files are the raw records behind the README's Verification section. They are shipped with the
solution for reviewers; agents never see `solution/`.

| File | What it records |
|---|---|
| `calibration_table.txt` | Per-dataset error quantiles and pass rates at the tolerances 0.50 (cascade size) / 0.10 (load reduction), with the tolerance rule |
| `calibration_runs.jsonl` | One row per (parameter set, replicate): each estimator's errors against that replicate's truth |
| `control_results.json` | Every control graded by the real verifier image: reward, failed checks, runtime, whether a `reward.json` was left |
| `runs.txt` | Exit-path isolation, network block, offline oracle run, regeneration check, Harbor oracle and nop |
| `level_bounds.txt` | The disclosed activity-level bounds checked on all nine datasets, with the kernel timescale |
| `isolation_check.py`, `isolation_check.txt` | The verifier's run isolation on every exit path (ok, crash, no output, invalid JSON, timeout): processes, files anywhere and IPC objects of the runner audited after each run |
| `network_probe_estimator.py`, `network_block_check.txt` | The no-network filter checked in the verifier image run WITH internet access |
| `mmpp_comparator.py` | The structurally independent comparator (finite-state Markov-modulated level, Baum-Welch) graded as the control `mmpp`; its calibration rows are in `calibration_runs.jsonl` |
| `identifiability.py`, `ident_kernelbounds.py`, `identifiability.json` | Second-order (Whittle) identifiability analysis of the stated model with the shared level's spectrum and the shapes left free: closest alternative per tolerance-sized shift, with free kernels and with the stated kernel ranges |
"""


def shipped_name(name):
    return name[:-3] + ".txt" if name.endswith(".md") else name


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        text = (HERE / name).read_text(encoding="utf-8")
        for bad in ("dev/task-", "authoring/", ".calib_tmp", "PROJECT_LOG", "C:/Users", "/mnt/c/"):
            assert bad not in text or name.endswith(".py"), f"{name} still references {bad}"
        if name.endswith(".json"):
            json.loads(text)                                  # must stay valid JSON
        for stem in MD_STEMS:                                 # references between shipped records
            text = text.replace(f"{stem}.md", f"{stem}.txt")
        (DEST / shipped_name(name)).write_text(text, encoding="utf-8", newline="\n")
    for src, dst in LOGS.items():
        (DEST / dst).write_text((HERE / src).read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    (DEST / "README.txt").write_text(INDEX, encoding="utf-8", newline="\n")
    for stale in DEST.glob("*.md"):
        stale.unlink()
    print(f"shipped {len(FILES) + len(LOGS) + 1} files to {DEST}")


if __name__ == "__main__":
    main()

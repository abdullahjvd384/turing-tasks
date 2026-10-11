"""Copy the evidence the README cites into the upload (solution/evidence/, never seen by agents),
plus the generator into tests/ (independent source of the expected values).

usage: python ship_evidence.py
"""
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TASK = ROOT / "tasks" / "task-382828"
OUT = TASK / "solution" / "evidence"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(HERE.parent / "provenance" / "generate_data.py", TASK / "tests" / "generate_data.py")
    (OUT / "calibration_runs.jsonl").write_bytes((HERE / "calibration_runs.jsonl").read_bytes().replace(b"\r\n", b"\n"))
    if (HERE / "control_results.json").exists():
        shutil.copyfile(HERE / "control_results.json", OUT / "control_results.json")
    trials = {}
    for d in sorted((HERE / "blind_trials").iterdir()):
        for f in sorted(d.glob("grade_hidden*.json")):
            trials[f"{d.name}/{f.name}"] = json.loads(f.read_text())
    # write bytes so the shipped files have LF line endings on every platform
    (OUT / "blind_trial_grades.json").write_bytes((json.dumps(trials, indent=1) + "\n").encode())
    for f in ("blind_trials.md", "calibration_table.md", "runs.md", "README.md"):
        if (HERE / f).exists():
            text = (HERE / f).read_text(encoding="utf-8")
            # no repository-internal or machine paths in the shipped copy
            text = text.replace("dev/task-382828/evidence/", "solution/evidence/").replace("C:/Users/abdul/tf_trials/", "<sandbox>/")
            (OUT / f).write_bytes(text.replace("\r\n", "\n").encode("utf-8"))
    print("shipped:", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()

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
# records shipped as they are (LF line endings)
RECORDS = ("calibration_runs.jsonl", "real_hidden_runs.jsonl", "control_results.json", "trial_verifier_results.json")
NOTES = ("blind_trials.md", "calibration_table.md", "runs.md", "README.md")
# no repository-internal or machine paths in the shipped copies
REPLACE = (("dev/task-382828/evidence/", "solution/evidence/"), ("C:/Users/abdul/tf_trials/", "<sandbox>/"),
           ("C:\\Users\\abdul\\tf_trials\\", "<sandbox>\\"))


def clean(text):
    for a, b in REPLACE:
        text = text.replace(a, b)
    return text.replace("\r\n", "\n")


def main():
    if OUT.exists():
        shutil.rmtree(OUT)                      # nothing stale from an earlier version
    OUT.mkdir(parents=True)
    shutil.copyfile(HERE.parent / "provenance" / "generate_data.py", TASK / "tests" / "generate_data.py")
    for f in RECORDS:
        if (HERE / f).exists():
            (OUT / f).write_bytes(clean((HERE / f).read_text(encoding="utf-8")).encode("utf-8"))
    log = HERE / "prototypes" / "logs" / "regen_check_v5.log"
    if log.exists():
        text = "\n".join(l for l in log.read_text(encoding="utf-8").splitlines() if not l.startswith("OUT="))
        text = text.replace(str(ROOT).replace("\\", "/"), "<repo>").replace("/mnt/c/Users/abdul/OneDrive/Desktop/TB-tasks", "<repo>")
        (OUT / "regen_check.log").write_bytes((text + "\n").encode("utf-8"))
    trials = {}
    for d in sorted((HERE / "blind_trials").iterdir()):
        for f in sorted(d.glob("grade_*.json")):
            trials[f"{d.name}/{f.name}"] = json.loads(f.read_text())
    # write bytes so the shipped files have LF line endings on every platform
    (OUT / "blind_trial_grades.json").write_bytes(clean(json.dumps(trials, indent=1) + "\n").encode("utf-8"))
    for f in NOTES:
        if (HERE / f).exists():
            (OUT / f).write_bytes(clean((HERE / f).read_text(encoding="utf-8")).encode("utf-8"))
    print("shipped:", sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()

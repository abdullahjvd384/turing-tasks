"""Copy the records the README cites into solution/evidence/ (sanitised: no local paths)."""
import glob
import json
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "tasks" / "task-393492" / "solution" / "evidence"
OUT.mkdir(parents=True, exist_ok=True)


def clean(text):
    text = re.sub(r"[A-Za-z]:[\\/][^\s\"']*", "<local path>", text)
    return re.sub(r"/mnt/c/[^\s\"']*", "<local path>", text)


def jsonl(rows, name):
    (OUT / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")


cal = [json.loads(l) for l in open(HERE / "calibration_runs.jsonl")]
jsonl(cal, "calibration_runs.jsonl")
se = []
for f in sorted(glob.glob(str(HERE / "se_scan_hidden_*.jsonl"))):
    se += [json.loads(l) for l in open(f)]
jsonl(se, "se_scan.jsonl")
prof = [json.loads(l) for l in open(HERE / "profile_scan.jsonl")]
for r in prof:
    r.pop("boundary_fit", None)
jsonl(prof, "profile_scan.jsonl")
for name in ("calibration_table.txt", "profile_table.txt"):
    shutil.copyfile(HERE / name, OUT / name)
shutil.copyfile(HERE / "logs" / "facts.txt", OUT / "facts.txt")
(OUT / "isolation_check.py").write_text((HERE / "isolation_check.py").read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
iso = (HERE / "logs" / "image_checks.log").read_text(encoding="utf-8")
(OUT / "isolation_check.txt").write_text(clean(iso), encoding="utf-8", newline="\n")
res = {}
for f in sorted(glob.glob(str(HERE / "control_results_*.json")), key=lambda p: ("final" in p, p)):
    res.update(json.loads(open(f).read()))
(OUT / "control_results.json").write_text(clean(json.dumps(res, indent=1)), encoding="utf-8", newline="\n")
if (HERE / "runs.txt").exists():
    (OUT / "runs.txt").write_text(clean((HERE / "runs.txt").read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
print(sorted(p.name for p in OUT.iterdir()))

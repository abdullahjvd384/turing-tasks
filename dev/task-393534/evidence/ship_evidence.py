"""Copy the records the README cites into solution/evidence/ (sanitised: no local paths)."""
import glob
import json
import re
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "tasks" / "task-393534" / "solution" / "evidence"
OUT.mkdir(parents=True, exist_ok=True)


def clean(text):
    text = re.sub(r"[A-Za-z]:[\\/][^\s\"']*", "<local path>", text)
    return re.sub(r"/mnt/c/[^\s\"']*", "<local path>", text)


def jsonl(rows, name):
    (OUT / name).write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8", newline="\n")


rows = [json.loads(l) for l in open(HERE / "calibration_runs.jsonl")]
cal = list({(r["name"], r["r"], r["method"]): r for r in rows}.values())
for r in cal:
    r.pop("theta", None)
jsonl(cal, "calibration_runs.jsonl")
jsonl([json.loads(l) for l in open(HERE / "profile_scan.jsonl")], "profile_scan.jsonl")
screens = []
for f in ("screen.jsonl",):
    if (HERE / "logs" / f).exists():
        screens += [json.loads(l) for l in open(HERE / "logs" / f)]
for f in ("screen2.log", "screen3.log", "screen4.log", "screen5.log", "screen6.log"):
    if (HERE / "logs" / f).exists():
        screens += [json.loads(l) for l in open(HERE / "logs" / f) if l.startswith("{")]
jsonl(list({(r["method"], r["name"]): r for r in screens}.values()), "smoother_screen.jsonl")
for name in ("calibration_table.txt", "profile_table.txt", "facts.txt"):
    shutil.copyfile(HERE / name, OUT / name)
(OUT / "isolation_check.py").write_text((HERE / "isolation_check.py").read_text(encoding="utf-8"),
                                       encoding="utf-8", newline="\n")
(OUT / "isolation_check.txt").write_text(clean((HERE / "logs" / "image_checks.log").read_text(encoding="utf-8")),
                                         encoding="utf-8", newline="\n")
res = {}
for f in sorted(glob.glob(str(HERE / "control_results_*.json"))):
    res.update(json.loads(open(f).read()))
(OUT / "control_results.json").write_text(clean(json.dumps(res, indent=1)), encoding="utf-8", newline="\n")
if (HERE / "runs.txt").exists():
    (OUT / "runs.txt").write_text(clean((HERE / "runs.txt").read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
print(sorted(p.name for p in OUT.iterdir()))

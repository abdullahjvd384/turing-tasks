"""Merge the v6 calibration pieces into calibration_runs.jsonl and the v6 control lanes into control_results.json.
Calibration: reference rows from calibration_v6_oracle.jsonl, the independent method's rows from
calibration_v6_hist.jsonl (and calibration_v6_h*.jsonl for any file recalibrated on a changed specification).
Controls: lanes F (contract / exploit), A (traps) and P (correct methods, stand-ins), all on the final files unless
a file is listed in CHANGED_AFTER (then a reward 0 is kept only if a check fails on an unchanged file).
The v5 records are archived under logs/superseded_v5_*."""
import ast
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOGS = HERE / "logs"
CHANGED_AFTER = {"F": {"hidden_1", "hidden_2", "hidden_4", "hidden_6"},   # {lane: set of hidden files regenerated after that lane started}
                 **{lane: {"hidden_1"} for lane in ("A", "A2", "A3", "A4", "P", "P2")}}   # v6b: only hidden_1 regenerated


def rows(name):
    f = HERE / name
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


for old in ("calibration_runs.jsonl", "control_results.json"):
    if (HERE / old).exists() and not (LOGS / f"superseded_v5_{old}").exists():
        shutil.copy(HERE / old, LOGS / f"superseded_v5_{old}")
merged = {(r["spec"], r["rep"]): r for r in rows("calibration_v6_oracle.jsonl")}
for f in sorted(HERE.glob("calibration_v6_h[0-9]*.jsonl")):
    for r in rows(f.name):
        merged[(r["spec"], r["rep"])] = r
for r in rows("calibration_v6_hist.jsonl"):
    key = (r["spec"], r["rep"])
    if key in merged and merged[key]["seed"] == r["seed"]:
        merged[key]["est"]["hist_density"] = r["est"]["hist_density"]
        merged[key]["sec"]["hist_density"] = r["sec"]["hist_density"]
out = [merged[k] for k in sorted(merged)]
(HERE / "calibration_runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8", newline="\n")
print(f"calibration_runs.jsonl: {len(out)} rows, {sum('hist_density' in r['est'] for r in out)} with the independent method")

src = (HERE / "run_controls.py").read_text(encoding="utf-8")
node = next(n for n in ast.parse(src).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "EXPECT")
EXPECT = ast.literal_eval(node.value)
res, lane_of = {}, {}
for lane in ("F", "A", "A2", "A3", "A4", "P", "P2", "E", "B1", "B2", "B4"):     # B1, B2, B4: re-graded on the v6b files
    f = HERE / f"control_results_v6_{lane}.json"
    if f.exists():
        for k, v in json.loads(f.read_text()).items():
            if v.get("reward") in ("0", "1"):
                res[k], lane_of[k] = v, lane
ALL = {f"hidden_{k}" for k in range(1, 7)}
for k, v in res.items():
    v["expected_reward"] = EXPECT.get(k)
    v["as_expected"] = EXPECT.get(k) is None or int(v["reward"]) == EXPECT[k]
    changed = CHANGED_AFTER.get(lane_of[k], set())
    if not changed:
        v["graded_on"] = "final files"
        continue
    files = sorted({x.split("[")[1].split("]")[0] for x in v.get("failed", []) if "[" in x} & (ALL - changed))
    assert v["reward"] == "0" and files, (k, v["reward"], v.get("failed"))
    v["graded_on"] = f"earlier data; fails unchanged {', '.join(files[:2])}"
(HERE / "control_results.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
print(f"control_results.json: {len(res)} controls; not yet graded: {sorted(set(EXPECT) - set(res))}")
print("not as expected:", [k for k, v in res.items() if not v["as_expected"]])

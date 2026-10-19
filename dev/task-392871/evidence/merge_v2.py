"""Merge the v2 calibration pieces into calibration_runs.jsonl and the v2 control lanes into control_results.json.
Calibration: reference rows from calibration_v2_oracle.jsonl (hidden_1, 2, 4, 5, 6) and calibration_v2_h3.jsonl
(hidden_3 on its final specification: 12,000 vehicles, more one-day stays); the independent method's rows from
calibration_v2_hist.jsonl and calibration_v2_h3_hist.jsonl. The v1 records are archived under logs/superseded_v1_*.
Controls: lanes F (graded before hidden_3 was regenerated: a reward 0 is kept only if a check fails on a file that
did not change), T and P (final files)."""
import ast
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOGS = HERE / "logs"


def rows(name):
    f = HERE / name
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


for old in ("calibration_runs.jsonl", "calibration_traps.jsonl", "control_results.json"):
    if (HERE / old).exists() and not (LOGS / f"superseded_v1_{old}").exists():
        shutil.copy(HERE / old, LOGS / f"superseded_v1_{old}")
merged = {(r["spec"], r["rep"]): r for r in rows("calibration_v2_oracle.jsonl") if r["spec"] != "hidden_3"}
merged.update({(r["spec"], r["rep"]): r for r in rows("calibration_v2_h3.jsonl")})
for src in ("calibration_v2_hist.jsonl", "calibration_v2_h3_hist.jsonl"):
    for r in rows(src):
        if r["spec"] == "hidden_3" and src == "calibration_v2_hist.jsonl":
            continue                                   # earlier hidden_3 specification
        key = (r["spec"], r["rep"])
        if key in merged:
            assert merged[key]["seed"] == r["seed"], key
            merged[key]["est"]["hist_density"] = r["est"]["hist_density"]
            merged[key]["sec"]["hist_density"] = r["sec"]["hist_density"]
out = [merged[k] for k in sorted(merged)]
(HERE / "calibration_runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8", newline="\n")
(HERE / "calibration_traps.jsonl").unlink(missing_ok=True)
print(f"calibration_runs.jsonl: {len(out)} rows, {sum('hist_density' in r['est'] for r in out)} with the independent method")

src = (HERE / "run_controls.py").read_text(encoding="utf-8")
node = next(n for n in ast.parse(src).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "EXPECT")
EXPECT = ast.literal_eval(node.value)
res, lane_of = {}, {}
for lane in ("F", "T", "T2", "T3", "P", "E"):
    f = HERE / f"control_results_v2_{lane}.json"
    if f.exists():
        for k, v in json.loads(f.read_text()).items():
            if v.get("reward") in ("0", "1"):
                res[k], lane_of[k] = v, lane
UNCHANGED = {f"hidden_{k}" for k in (1, 2, 4, 5, 6)}
for k, v in res.items():
    v["expected_reward"] = EXPECT.get(k)
    v["as_expected"] = EXPECT.get(k) is None or int(v["reward"]) == EXPECT[k]
    if lane_of[k] in ("T", "T2", "T3", "P", "E"):
        v["graded_on"] = "final files"
        continue
    files = sorted({x.split("[")[1].split("]")[0] for x in v.get("failed", []) if "[" in x} & UNCHANGED)
    assert v["reward"] == "0" and files, (k, v["reward"], v.get("failed"))
    v["graded_on"] = f"earlier hidden_3; fails unchanged {', '.join(files[:2])}"
(HERE / "control_results.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
print(f"control_results.json: {len(res)} controls; not yet graded: {sorted(set(EXPECT) - set(res))}")
print("not as expected:", [k for k, v in res.items() if not v["as_expected"]])

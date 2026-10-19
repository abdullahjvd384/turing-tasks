"""Merge the v2 calibration pieces into calibration_runs.jsonl and the v2 control lanes into control_results.json.
Calibration: reference rows from calibration_v2_oracle.jsonl (hidden_1..5) and calibration_v2_h6.jsonl (hidden_6 on its
final specification: 12,000 plants, more one-day stays); the independent method's rows from calibration_v2.jsonl
(hidden_1..3, first run) and calibration_v2_hist.jsonl. The v1 records are archived under logs/superseded_v1_*.
Controls: control_results_v2_fast.json, _A.json, _B.json (later lanes win); a control graded before hidden_6 was
regenerated keeps its reward only if it fails a check on a byte-identical file (hidden_1..5), noted in graded_on."""
import ast
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOGS = HERE / "logs"


def rows(name):
    f = HERE / name
    return [json.loads(l) for l in f.read_text().splitlines() if l.strip()] if f.exists() else []


# ---- calibration
for old in ("calibration_runs.jsonl", "calibration_runs_hist.jsonl"):
    if (HERE / old).exists() and not (LOGS / f"superseded_v1_{old}").exists():
        shutil.copy(HERE / old, LOGS / f"superseded_v1_{old}")
merged = {}
for r in rows("calibration_v2_oracle.jsonl"):
    if r["spec"] != "hidden_6":
        merged[(r["spec"], r["rep"])] = r
for r in rows("calibration_v2_h6.jsonl"):
    merged[(r["spec"], r["rep"])] = r
for k in [k for k in merged if k[0] == "hidden_2"]:      # hidden_2 regenerated (more one-day stays): final rows only
    del merged[k]
for r in rows("calibration_v2_h2.jsonl"):
    merged[(r["spec"], r["rep"])] = r
for src in ("calibration_v2.jsonl", "calibration_v2_hist.jsonl"):
    for r in rows(src):
        if r["spec"] == "hidden_2" or (r["spec"] == "hidden_6" and src == "calibration_v2.jsonl"):
            continue
        if "hist_density" not in r["est"]:
            continue
        key = (r["spec"], r["rep"])
        if key not in merged:
            continue                                   # the reference row of that replicate is required
        assert merged[key]["seed"] == r["seed"], key
        merged[key]["est"]["hist_density"] = r["est"]["hist_density"]
        merged[key]["sec"]["hist_density"] = r["sec"]["hist_density"]
out = [merged[k] for k in sorted(merged)]
(HERE / "calibration_runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8", newline="\n")
(HERE / "calibration_runs_hist.jsonl").unlink(missing_ok=True)
print(f"calibration_runs.jsonl: {len(out)} rows, {sum('hist_density' in r['est'] for r in out)} with the independent method")

# ---- controls
src = (HERE / "run_controls.py").read_text(encoding="utf-8")
node = next(n for n in ast.parse(src).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "EXPECT")
EXPECT = ast.literal_eval(node.value)
if (HERE / "control_results.json").exists() and not (LOGS / "superseded_v1_control_results.json").exists():
    shutil.copy(HERE / "control_results.json", LOGS / "superseded_v1_control_results.json")
res, lane_of = {}, {}
for lane in ("fast", "A", "B", "C", "D", "E", "G"):
    f = HERE / f"control_results_v2_{lane}.json"
    if f.exists():
        for k, v in json.loads(f.read_text()).items():
            if v.get("reward") in ("0", "1"):
                res[k], lane_of[k] = v, lane
# files byte-identical between a lane's grading and the final data (hidden_6 changed after lanes fast/A started,
# hidden_2 after lanes B-E); lane G graded the final files
UNCHANGED = {"fast": {"hidden_1", "hidden_3", "hidden_4", "hidden_5"}, "A": {"hidden_1", "hidden_3", "hidden_4", "hidden_5"},
             **{l: {"hidden_1", "hidden_3", "hidden_4", "hidden_5", "hidden_6"} for l in ("B", "C", "D", "E")}}
FINAL_IMAGE_LANES = {"G"}
for k, v in res.items():
    v["expected_reward"] = EXPECT.get(k)
    v["as_expected"] = EXPECT.get(k) is None or int(v["reward"]) == EXPECT[k]
    if lane_of[k] in FINAL_IMAGE_LANES:
        v["graded_on"] = "final files"
        continue
    files = sorted({x.split("[")[1].split("]")[0] for x in v.get("failed", []) if "[" in x} & UNCHANGED[lane_of[k]])
    assert v["reward"] == "0" and files, (k, lane_of[k], v["reward"], v.get("failed"))
    v["graded_on"] = f"earlier data; fails unchanged {', '.join(files[:2])}"
missing = sorted(set(EXPECT) - set(res))
(HERE / "control_results.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8", newline="\n")
print(f"control_results.json: {len(res)} controls; not yet graded: {missing}")
print("not as expected:", [k for k, v in res.items() if not v["as_expected"]])

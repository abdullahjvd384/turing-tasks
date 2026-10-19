"""Collect a control result from its verifier log directory (container finished after its run_controls client was
killed). Same fields as run_controls.grade(), from reward.txt/reward.json and ctrf.json.
usage (inside WSL): python3 harvest.py <name> <logs_dir> <out_json>"""
import json
import sys
from pathlib import Path

name, logs, out = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
rj, rt = logs / "reward.json", logs / "reward.txt"
if rj.exists():
    reward = str(int(float(json.loads(rj.read_text()).get("reward", -1))))
elif rt.exists():
    reward = rt.read_text().strip()
else:
    raise SystemExit(f"{name}: no reward yet")
ctrf = json.loads((logs / "ctrf.json").read_text())
tests = ctrf["results"]["tests"]
summary = ctrf["results"]["summary"]
failed = []
for t in tests:
    if t["status"] != "passed":
        tr = t.get("trace", "")
        i = tr.find("AssertionError: ")
        msg = tr[i:i + 160].splitlines()[0] if i >= 0 else t.get("message", "")
        failed.append(f"tests/test_state.py::{t['name'].split('::')[-1]} - {msg}"[:220])
res = {"reward": reward, "seconds": round((summary["stop"] - summary["start"]) / 1000.0
                                         if summary["stop"] > 1e11 else summary["stop"] - summary["start"], 1),
       "n_passed": sum(t["status"] == "passed" for t in tests), "n_failed": len(failed), "ctrf_summary": summary,
       "failed": failed[:30], "docker_exit": 0, "reward_json_present": rj.exists(), "harvested": True}
d = json.loads(out.read_text()) if out.exists() else {}
d[name] = res
out.write_text(json.dumps(d, indent=1) + "\n")
print(name, "reward", reward, "failed", len(failed), [f.split(" - ")[0].split("::")[-1] for f in failed][:8])

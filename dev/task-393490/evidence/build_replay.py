"""replay_answers.json: estimates of the science controls computed once outside the verifier (calibrate.py records:
replay_one_path.jsonl, replay_fast.jsonl, cmp_*.jsonl), keyed by method and dataset query, for grading by replay."""
import glob, json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tasks" / "task-393490" / "tests"))
import generate_data as G  # noqa: E402
out = {}
for p in ["replay_one_path.jsonl", "replay_fast.jsonl"] + sorted(glob.glob(str(HERE / "cmp_*.jsonl"))):
    for l in open(HERE / p):
        r = json.loads(l)
        if r.get("r", 0) != 0:
            continue
        s = G.SPECS[r["name"]]
        key = f"{float(s['target']):.3f}_{float(s['a']):.3f}_{float(s['b']):.3f}"
        out.setdefault(r["method"], {})[key] = {"tau_ab_ms": r["tau_ab_ms"], "tau_ba_ms": r["tau_ba_ms"]}
(HERE / "replay_answers.json").write_text(json.dumps(out, indent=1))
print({k: len(v) for k, v in out.items()})

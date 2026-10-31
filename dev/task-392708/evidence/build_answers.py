"""Build replay_answers.json, oracle_answers.json, fixed_answer.json (solution/evidence/) from the stored runs."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "tasks" / "task-392708"
EV = TASK / "solution" / "evidence"
CAL = ROOT / "dev" / "task-392708" / "calib"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


keys = {}
for h in range(1, 7):
    shipped = TASK / "tests" / "data" / f"hidden_{h}" / "hidden_calls.csv"
    copy = CAL / "data" / f"hidden_{h}_k0" / "calls.csv"
    assert sha(shipped) == sha(copy), h
    keys[h] = sha(shipped)
rep = {}
for l in open(ROOT / "dev" / "task-392708" / "evidence" / "sci_results.jsonl"):
    r = json.loads(l)
    assert r["rc"] == 0, r
    rep.setdefault(r["label"], {})[r["sha256"]] = r["est"]
for m in ("nomh", "ar_level", "independent"):
    for h in range(1, 7):
        rep.setdefault(m, {})[keys[h]] = json.load(open(CAL / "out" / f"{m}_hidden_dataset_{h}_k0.json"))
for m, d in rep.items():
    assert set(d) == set(keys.values()), (m, len(d))
orc = {}
for h in range(1, 7):
    e = json.load(open(CAL / "out" / f"reference_hidden_dataset_{h}_k0.json"))
    e["order"] = h
    orc[keys[h]] = e
(EV / "replay_answers.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
(EV / "oracle_answers.json").write_text(json.dumps(orc, indent=1), encoding="utf-8")
(EV / "fixed_answer.json").write_text(json.dumps(json.load(open(CAL / "out" / "reference_dev_dataset_1_k0.json")), indent=1),
                                      encoding="utf-8")
print({m: len(d) for m, d in rep.items()})

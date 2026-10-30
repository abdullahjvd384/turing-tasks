"""Re-key the stored estimates after the v1.1 renaming (2026-10-30): the hidden files were renamed
hidden_trips.csv -> hidden_calls.csv with header time,species instead of time,region; every data row is
identical (checked row by row against the v1.0 files in ../old_tests_data). Each stored estimate is moved from
the SHA-256 of the old file to the SHA-256 of the new file of the same hidden dataset, and its output keys are
renamed (propagation_matrix -> response_matrix, propagated_fraction -> response_fraction). The identity check
(identity.jsonl: every method re-run with the renamed code on hidden_1) must reproduce the stored values first.
usage: python rekey_answers.py
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / "old_tests_data"
NEW = HERE.parents[2] / "tasks" / "task-393534" / "tests" / "data"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


old2new = {}
for k in range(1, 7):
    a = OLD / f"hidden_{k}" / "hidden_trips.csv"; b = NEW / f"hidden_{k}" / "hidden_calls.csv"
    ra = a.read_text().splitlines()[1:]; rb = b.read_text().splitlines()[1:]
    assert ra == rb, f"hidden_{k}: data rows differ"
    old2new[sha(a)] = sha(b)


def rename(est):
    out = {"response_matrix": est["propagation_matrix"], "response_fraction": est["propagated_fraction"]}
    if "order" in est:
        out["order"] = est["order"]
    return out


rep = json.loads((HERE / "replay_answers.json").read_text())
if any("response_matrix" in e for d in rep.values() for e in d.values()):
    raise SystemExit("already re-keyed")
rep = {m: {old2new[s]: rename(e) for s, e in d.items()} for m, d in rep.items()}
orc = {old2new[s]: rename(e) for s, e in json.loads((HERE / "oracle_answers.json").read_text()).items()}
fx = rename(json.loads((HERE / "fixed_answer.json").read_text()))
(HERE / "replay_answers.json").write_text(json.dumps(rep, indent=1))
(HERE / "oracle_answers.json").write_text(json.dumps(orc, indent=1))
(HERE / "fixed_answer.json").write_text(json.dumps(fx, indent=1))
print("re-keyed", {m: len(d) for m, d in rep.items()}, len(orc))

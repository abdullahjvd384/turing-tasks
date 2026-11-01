"""Stage a TEMPORARY copy of the #381774 task for verifier-mechanics tests (dev/task-381774/infra/stage/task):
tests/ and environment/ from the task folder with the data of infra/tmpdata (generate_data.py output),
solution/estimate.py replaced by a trivial program (no fit) and solution/evidence/ with truth-based stored answers
(oracle_answers.json = the truth, so every exploit / contract / isolation control has a correct answer to abuse;
replay_answers.json: "independent" = truth (must score 1), "plain" = truth + 0.1 on A (must score 0)).
Never used for the real validation."""
import hashlib
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-381774"
TMP = HERE / "tmpdata"
ST = HERE / "stage" / "task"
shutil.rmtree(HERE / "stage", ignore_errors=True)
shutil.copytree(TASK / "tests", ST / "tests", ignore=shutil.ignore_patterns("data", "__pycache__"))
shutil.copytree(TMP / "tests" / "data", ST / "tests" / "data")
(ST / "environment").mkdir(parents=True)
shutil.copy(TASK / "environment" / "Dockerfile", ST / "environment" / "Dockerfile")
shutil.copytree(TMP / "environment" / "data", ST / "environment" / "data")
shutil.copytree(TASK / "solution", ST / "solution", ignore=shutil.ignore_patterns("__pycache__", "*.json", "*.txt"))
(ST / "solution" / "estimate.py").write_text('''"""Trivial stand-in estimator (mechanics test only): A = 0.1 everywhere, f = 0.5."""
import argparse, json
def estimate(d):
    return {"response_matrix": [[0.1] * 3 for _ in range(3)], "response_fraction": [0.5] * 3}
if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", required=True); ap.add_argument("--output", required=True)
    a = ap.parse_args()
    json.dump(estimate(a.data_dir), open(a.output, "w"))
''', encoding="utf-8")
gt = json.loads((TMP / "tests" / "data" / "ground_truth.json").read_text())
oracle, indep, plain = {}, {}, {}
for k in range(1, 7):
    s = hashlib.sha256((TMP / "tests" / "data" / f"hidden_{k}" / "hidden_calls.csv").read_bytes()).hexdigest()
    t = gt[f"hidden_{k}"]
    ans = {"response_matrix": t["response_matrix"], "response_fraction": t["response_fraction"]}
    oracle[s] = dict(ans, order=k)
    indep[s] = ans
    plain[s] = {"response_matrix": [[x + 0.1 for x in r] for r in t["response_matrix"]],
                "response_fraction": t["response_fraction"]}
ev = ST / "solution" / "evidence"
(ev / "oracle_answers.json").write_text(json.dumps(oracle, indent=1))
(ev / "replay_answers.json").write_text(json.dumps({"independent": indep, "plain": plain}, indent=1))
(ev / "fixed_answer.json").write_text(json.dumps({"response_matrix": [[0.1] * 3] * 3, "response_fraction": [0.5] * 3}))
print("staged", ST)

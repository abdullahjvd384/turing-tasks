"""Reference estimates for the exploit/isolation controls (task 393545, v4): oracle_answers.json keyed by the
number of records of each hidden file, fixed_answer.json = the estimate on development dataset 1.
Uses the reference's calibration records when present (rep 0 = the shipped hidden file), else refits.

usage: python oracle_answers.py <task_dir> [calibration.jsonl]
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

TASK = Path(sys.argv[1]).resolve()
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(TASK / "solution"))
import estimate as E   # noqa: E402

KEYS = ("mean_encamped", "mean_travelling", "sd_encamped")
truth = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())
cal = {}
if len(sys.argv) > 2:
    for line in Path(sys.argv[2]).read_text().splitlines():
        r = json.loads(line)
        if r["method"] == "oracle" and r["rep"] == 0 and isinstance(r["err"], dict):
            cal[r["spec"]] = r["est"]


def fit(d):
    Z, AB, MS, off = E.load(str(d))
    h, w, em, ll = E.fit(Z, AB, MS, off)
    return E.summarise(h, w, em)


ans = {}
for ds in sorted(truth):
    f = TASK / "tests" / "data" / ds / "hidden_records.csv"
    n = sum(1 for _ in open(f)) - 1
    if ds in cal:
        est = cal[ds]
    else:
        tmp = Path(tempfile.mkdtemp(prefix="oa_"))
        shutil.copy(f, tmp / "records.csv")
        est = fit(tmp)
        shutil.rmtree(tmp)
    print(ds, {k: round(est[k] / truth[ds][k] - 1, 4) for k in KEYS}, flush=True)
    ans[str(n)] = {k: est[k] for k in KEYS}
(HERE / "oracle_answers.json").write_text(json.dumps(ans, indent=1))
(HERE / "fixed_answer.json").write_text(json.dumps(fit(TASK / "environment" / "data" / "dataset_1"), indent=1))
print("written")

"""Reference estimates for the exploit/isolation controls (task 382876): oracle_answers.json keyed by a
fingerprint of each hidden line list (number of cases and the sums of the arrival, departure and onset days).

usage: python oracle_answers.py <task_dir>
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

TASK = Path(sys.argv[1]).resolve()
HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("reference_estimator", TASK / "solution" / "estimate.py")
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)


def fingerprint(raw):
    return f"{len(raw)}_{int(raw[:, 1].sum())}_{int(raw[:, 2].sum())}_{int(raw[:, 3].sum())}"


if __name__ == "__main__":
    truth = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())
    ans = {}
    for ds in sorted(truth):
        d = TASK / "tests" / "data" / ds
        study = json.loads((d / "hidden_study.json").read_text())
        raw = np.loadtxt(d / "hidden_cases.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
        med, q95 = E.fit(E.LineList(raw[:, 1], raw[:, 2], raw[:, 3], int(study["study_end_day"])),
                         int(study["last_departure_day"]))
        print(ds, f"median {med - truth[ds]['median']:+.3f}  q95 {q95 - truth[ds]['q95']:+.3f}", flush=True)
        ans[fingerprint(raw)] = {"dataset": ds, "median": float(med), "q95": float(q95)}
    (HERE / "oracle_answers.json").write_text(json.dumps(ans, indent=1) + "\n")

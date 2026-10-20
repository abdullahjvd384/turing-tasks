"""Reference estimates for the exploit/isolation controls (task 393448): oracle_answers.json keyed by the
number of recorded alarms of each hidden file, fixed_answer.json = the estimate on development dataset 1.

usage: python oracle_answers.py <task_dir>
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

TASK = Path(sys.argv[1]).resolve()
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(TASK / "solution"))
import estimate as E   # noqa: E402

truth = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())
ans = {}
for ds in sorted(truth):
    tmp = Path(tempfile.mkdtemp(prefix="oa_"))
    for f in (TASK / "tests" / "data" / ds).iterdir():
        shutil.copy(f, tmp / f.name.replace("hidden_", ""))
    r = E.estimate(str(tmp)); shutil.rmtree(tmp)
    A = np.asarray(r["branching_matrix"]); T = np.asarray(truth[ds]["branching_matrix"])
    print(ds, "maxA %.3f rho %+.3f maxf %.3f" % (np.abs(A - T).max(), np.max(np.abs(np.linalg.eigvals(A))) - truth[ds]["spectral_radius"],
          np.abs(np.asarray(r["endogenous_fraction"]) - truth[ds]["endogenous_fraction"]).max()), flush=True)
    ans[str(truth[ds]["n_recorded"])] = r
(HERE / "oracle_answers.json").write_text(json.dumps(ans, indent=1))
(HERE / "fixed_answer.json").write_text(json.dumps(E.estimate(str(TASK / "environment" / "data" / "dataset_1")), indent=1))
print("written")

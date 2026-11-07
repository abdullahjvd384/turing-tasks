"""Reference fits for the exploit/isolation controls (task 392762): oracle_answers.json keyed by the number of
recorded stops of each hidden file, holding the reference's fitted branching matrix (controls.py derives the
scored quantities from it exactly as the reference does).

usage: python oracle_answers.py <task_dir>
"""
import json
import shutil
import sys
import tempfile
import time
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
    t0 = time.time()
    A, f = E.estimate_A(str(tmp))
    secs = time.time() - t0
    kappa, red = E.derived(A, E.empirical_rates(str(tmp)))
    shutil.rmtree(tmp)
    print(ds, "n %d  fit %.0f s  max |dkappa| %.3f  max |dR| %.3f" % (truth[ds]["n_recorded"], secs,
          np.abs(kappa - truth[ds]["cascade_size"]).max(), np.abs(red - truth[ds]["load_reduction"]).max()), flush=True)
    ans[str(truth[ds]["n_recorded"])] = {"branching_matrix": np.asarray(A).tolist(),
                                         "endogenous_fraction": np.asarray(f).tolist()}
(HERE / "oracle_answers.json").write_text(json.dumps(ans, indent=1))
print("written")

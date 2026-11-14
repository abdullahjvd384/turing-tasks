"""Control smoother_s<w>: GPT-6's pooled level smoother (smoother_gpt.py: plain Hawkes, no bursts, no common
shocks, one response matrix for every trade, the level a Gaussian smoother of width w bins of 120 s). Its response
matrix is reported as response_matrix and its spectral radius as the reflexivity. It has no notion of a common
shock (every decision it does not attribute to a trigger is a background decision), so its shock_fraction is 0 for
every instrument. usage: smoother_wrap.py --smooth W --data-dir D --output F"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

a = sys.argv[1:]
w, d, o = (a[a.index(k) + 1] for k in ("--smooth", "--data-dir", "--output"))
with tempfile.TemporaryDirectory() as tmp:
    out = Path(tmp) / "s.json"
    subprocess.run([sys.executable, str(Path(__file__).with_name("smoother_gpt.py")), "--data-dir", d,
                    "--output", str(out), "--smooth", w], check=True)
    r = json.loads(out.read_text())
A = np.maximum(np.asarray(r["branching_matrix"], float), 0.0)
ans = {"response_matrix": A.round(6).tolist(),
       "reflexivity": round(float(np.max(np.abs(np.linalg.eigvals(A)))), 6),
       "endogenous_fraction": np.clip(r["endogenous_fraction"], 0, 1).round(6).tolist(),
       "shock_fraction": [0.0] * A.shape[0]}   # no common-shock component in this model
Path(o).write_text(json.dumps(ans, indent=1))

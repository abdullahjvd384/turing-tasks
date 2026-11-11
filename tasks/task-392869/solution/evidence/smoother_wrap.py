"""Control smoother_s<w>: GPT-6's pooled level smoother (smoother_gpt.py: plain Hawkes, no bursts, one response
matrix for every trade, the level a Gaussian smoother of width w bins of 120 s). It has no notion of a trade's role
in its decision, so its single matrix is reported as both primary_response and followon_response. It has no burst
composition either, so the decision-level reflexivity rho(BP + BL C) cannot be formed; the smoother's own spectral
radius (of its single matrix) is reported as the reflexivity. usage: smoother_wrap.py --smooth W --data-dir D --output F"""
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
ans = {"primary_response": A.round(6).tolist(), "followon_response": A.round(6).tolist(),
       "reflexivity": round(float(np.max(np.abs(np.linalg.eigvals(A)))), 6),
       "endogenous_fraction": np.clip(r["endogenous_fraction"], 0, 1).round(6).tolist()}
Path(o).write_text(json.dumps(ans, indent=1))

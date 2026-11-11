"""Control smoother_s<w>: GPT-6's pooled level smoother (smoother_gpt.py: plain Hawkes, no bursts, no trade sides,
one response matrix A for every trade regardless of side, the level a Gaussian smoother of width w bins of 120 s).
It has no notion of a trade side, so the side split is the one a side-blind model implies: an evoked decision is
equally likely to have either side, hence same_side_response = opposite_side_response = A / 2, and the imbalance
next-generation matrix (S - O)(I + C) is the zero matrix, so imbalance_reflexivity = 0. Its endogenous fractions are
reported as they are; with no error model, misclassified_fraction = 0. usage: smoother_wrap.py --smooth W --data-dir D --output F"""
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
half = (A / 2.0).round(6).tolist()
ans = {"same_side_response": half,
       "opposite_side_response": half,
       "imbalance_reflexivity": 0.0,          # S - O = 0 in a side-blind model
       "endogenous_fraction": np.clip(r["endogenous_fraction"], 0, 1).round(6).tolist(),
       "misclassified_fraction": [0.0, 0.0, 0.0]}  # a side-blind model has no error model
Path(o).write_text(json.dumps(ans, indent=1))

"""Normalise stored fit outputs (cal/*.json): key response_matrix -> coupling_matrix (variants.py before
2026-11-01 evening) and the reference's post-fit rule (entries below 0.01 reported as 0) applied to every
estimate except the smoother controls (GPT-6's program, kept as written). Idempotent; the rule acts after the fit,
so the result equals a re-run of the current code. usage: python normalize_outputs.py <dev_task_dir>"""
import json, sys
from pathlib import Path
import numpy as np
for f in sorted((Path(sys.argv[1]) / "cal").glob("*.json")):
    o = json.loads(f.read_text())
    if "response_matrix" in o:
        o["coupling_matrix"] = o.pop("response_matrix")
    if not f.name.startswith("smooth"):
        A = np.asarray(o["coupling_matrix"], float)
        o["coupling_matrix"] = np.where(A < 0.01, 0.0, A).round(6).tolist()
    f.write_text(json.dumps(o, indent=1))
print("normalised")

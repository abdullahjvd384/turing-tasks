"""Diagnostic data: one specification with a component switched off (not shipped).

usage: python gen_variant.py NAME OFFSET OUT_DIR VARIANT   VARIANT: noalarm (r = 0) | nosilence (psi0 = 1)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks" / "task-393448" / "tests"))
import generate_data as G  # noqa: E402

name, off, out, variant = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
sp = json.loads(json.dumps(G.SPECS[name]))
if variant == "noalarm":
    sp["alarm"]["r"] = 1e-9
elif variant == "nosilence":
    sp["sil"]["psi0"] = 1.0
G.SPECS[name] = sp
rec = G.run_one(name, out, off, keep_cause=True)
print(variant, rec["n_calls"], rec["n_seet"], np.round(rec["response_fraction"], 3))

"""Worst |error| per finished calibration / control fit in cal/: S / O / R_imb (signed) / f.
usage: python evalcal.py [method-prefix ...]"""
import json
import re
import sys
from pathlib import Path

import numpy as np

here = Path(__file__).parent
gt = json.loads((here.parents[1] / "tasks" / "task-404404" / "tests" / "data" / "ground_truth.json").read_text())
pref = sys.argv[1:]
for f in sorted((here / "cal").glob("*.json")):
    if f.name.endswith(".diag.json"):
        continue
    m = re.match(r"(.+)_k(\d)_hidden_(\d)$", f.stem)
    if not m or (pref and not any(m.group(1) == p for p in pref)):
        continue
    meth, k, i = m.group(1), int(m.group(2)), m.group(3)
    tr = gt[f"hidden_{i}"] if k == 0 else json.loads((here / "val" / f"hidden_{i}_k{k}" / "truth.json").read_text())
    es = json.loads(f.read_text())
    dS = np.abs(np.subtract(es["same_side_response"], tr["same_side_response"])).max()
    dO = np.abs(np.subtract(es["opposite_side_response"], tr["opposite_side_response"])).max()
    dR = es["imbalance_reflexivity"] - tr["imbalance_reflexivity"]
    df = np.abs(np.subtract(es["endogenous_fraction"], tr["endogenous_fraction"])).max()
    print(f"{meth:12s} k{k} hidden_{i}  S {dS:.4f}  O {dO:.4f}  Rimb {dR:+.4f}  f {df:.4f}")

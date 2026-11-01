"""Worst errors per fit: max|dB|, d(reflexivity), max|df|."""
import json, glob, os, sys
import numpy as np
rows = []
for f in sorted(glob.glob("out/*.json")):
    if f.endswith(".diag.json"):
        continue
    meth, ds = os.path.basename(f)[:-5].rsplit("_", 1)
    t = json.load(open(f"data/{ds}/truth.json")); o = json.load(open(f))
    dB = np.abs(np.asarray(o["decision_matrix"]) - np.asarray(t["decision_matrix"])).max()
    dr = o["reflexivity_index"] - t["reflexivity_index"]
    df = np.abs(np.asarray(o["endogenous_fraction"]) - np.asarray(t["endogenous_fraction"])).max()
    extra = ""
    dg = f[:-5] + ".diag.json"
    if os.path.exists(dg):
        d = json.load(open(dg)); extra = f"rhoA {d['rho_trade_weighted'] - t['reflexivity_index']:+.3f} pi {d['pi']} true {t['burst_probability']}"
    print(f"{meth:10s} {ds}: dB {dB:.3f}  drho {dr:+.3f}  df {df:.3f}   {extra}")

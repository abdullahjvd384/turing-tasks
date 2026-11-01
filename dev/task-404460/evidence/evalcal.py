"""Worst errors of every stored estimate: cal/<method>_k<k>_hidden_<i>.json against val/hidden_<i>_k<k>/truth.json
(k = 0: the shipped hidden file, truth from shipped/tests/data/ground_truth.json)."""
import glob, json, os, re, sys
import numpy as np
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
GT = json.load(open("shipped/tests/data/ground_truth.json")) if os.path.exists("shipped/tests/data/ground_truth.json") else {}
rows = {}
for f in sorted(glob.glob("cal/*.json")):
    m = re.match(r"cal/(.+)_k(\d+)_hidden_(\d)\.json$", f.replace("\\", "/"))
    if not m or f.endswith(".diag.json"):
        continue
    meth, k, i = m.group(1), int(m.group(2)), int(m.group(3))
    t = GT.get(f"hidden_{i}") if k == 0 else json.load(open(f"val/hidden_{i}_k{k}/truth.json"))
    if t is None:
        continue
    try:
        o = json.load(open(f))
    except ValueError:
        continue
    dB = float(np.abs(np.asarray(o["decision_matrix"]) - np.asarray(t["decision_matrix"])).max())
    dR = o["reflexivity_index"] - t["reflexivity_index"]
    dF = float(np.abs(np.asarray(o["endogenous_fraction"]) - np.asarray(t["endogenous_fraction"])).max())
    rows.setdefault(meth, []).append((k, i, dB, dR, dF))
for meth, rs in rows.items():
    print(f"== {meth}")
    for k, i, dB, dR, dF in sorted(rs):
        print(f"   k{k} hidden_{i}: max|dB| {dB:.4f}  dR {dR:+.4f}  max|df| {dF:.4f}")
    a = np.array([r[2:] for r in rs])
    print(f"   worst: {a[:,0].max():.4f} / {np.abs(a[:,1]).max():.4f} / {a[:,2].max():.4f}  ({len(rs)} fits)")

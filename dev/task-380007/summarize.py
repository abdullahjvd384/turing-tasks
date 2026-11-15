"""Score every answer in OUT_DIR (files <method>_<tag>.json) against <data root>/<tag>/truth.json.
usage: summarize.py OUT_DIR [DATA_ROOT]   (DATA_ROOT default: parent of OUT_DIR)"""
import json
import sys
from pathlib import Path

import numpy as np

out = Path(sys.argv[1]); root = Path(sys.argv[2]) if len(sys.argv) > 2 else out.parent
rows = []
for f in sorted(out.glob("*.json")):
    r = json.loads(f.read_text())
    tag = Path(r["data"]).name
    tp = root / tag / "truth.json"
    if not tp.exists():
        continue
    t = json.loads(tp.read_text())
    A = np.asarray(r["response_matrix"]); k = r["damping"]
    eA = np.abs(A - np.asarray(t["response_matrix"])).max()
    er = np.max(np.abs(np.linalg.eigvals(k * A))) - t["feedback_radius"]
    ef = np.abs(np.asarray(r["endogenous_fraction"]) - np.asarray(t["endogenous_fraction"])).max()
    rows.append((r["method"], tag, eA, k - t["damping"], er, ef, r["seconds"], t["n_trades"]))
print(f"{'method':12s} {'data':10s} {'|dA|max':>8s} {'dkappa':>8s} {'drhoN':>8s} {'|df|max':>8s} {'secs':>6s} {'n':>6s}")
for m, tag, a, k, rr, f, s, n in rows:
    print(f"{m:12s} {tag:10s} {a:8.4f} {k:+8.4f} {rr:+8.4f} {f:8.4f} {s:6.0f} {n:6d}")
for m in sorted({r[0] for r in rows}):
    sel = [r for r in rows if r[0] == m]
    print(f"WORST {m:12s} |dA| {max(r[2] for r in sel):.4f}  |dkappa| {max(abs(r[3]) for r in sel):.4f}  "
          f"|drhoN| {max(abs(r[4]) for r in sel):.4f}  |df| {max(r[5] for r in sel):.4f}  ({len(sel)} fits)")

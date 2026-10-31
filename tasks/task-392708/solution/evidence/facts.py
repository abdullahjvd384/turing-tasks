"""Every stated range of instruction.md against the generator and the shipped files (writes facts.txt).
usage: python facts.py TASK_DIR
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TASK = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(TASK / "tests"))
import generate_data as g  # noqa: E402

out = []
P = out.append
files = {f"dev/dataset_{k}": TASK / "environment" / "data" / f"dataset_{k}" for k in (1, 2, 3)}
files.update({f"hidden/dataset_{k}": TASK / "tests" / "data" / f"hidden_{k}" for k in range(1, 7)})
counts = {}
P("file              stored_calls  seg_len  min_calls  stored_share  record  sorted  calls_in_stored  ms")
for name, d in files.items():
    pre = "hidden_" if name.startswith("hidden") else ""
    st = pd.read_csv(d / f"{pre}storage.csv"); sg = pd.read_csv(d / f"{pre}segments.csv")
    ca = pd.read_csv(d / f"{pre}calls.csv")
    L = float(st.segment_length.iloc[0]); T0 = float(st.record_start.iloc[0]); T1 = float(st.record_end.iloc[0])
    nseg = int(round((T1 - T0) / L))
    k = np.floor((ca.time.to_numpy() - T0) / L).astype(int)
    kept = set(np.round((sg.start.to_numpy() - T0) / L).astype(int))
    inside = all(x in kept for x in np.unique(k))
    cnt = np.bincount(k, minlength=nseg)
    ok_min = all(cnt[x] >= int(st.min_calls.iloc[0]) for x in kept)
    srt = bool(np.all(np.diff(ca.time.to_numpy()) >= 0))
    ms = bool(np.allclose(np.round(ca.time.to_numpy() * 1000), ca.time.to_numpy() * 1000))
    counts[name] = len(ca)
    P(f"{name:17s} {len(ca):12d}  {L:7.0f}  {int(st.min_calls.iloc[0]):9d}  {len(kept) / nseg:12.3f}  "
      f"{T0:.0f}-{T1:.0f}  {srt}  {inside and ok_min}  {ms}  species {sorted(ca.species.unique().tolist())}")
hid = [v for k, v in counts.items() if k.startswith("hidden")]
dev = [v for k, v in counts.items() if k.startswith("dev")]
P(f"hidden stored calls {min(hid)} to {max(hid)}; largest dev {max(dev)}; ratio {max(hid) / max(dev):.4f}")
h = np.arange(0, 48, 1 / 600.)
worst = 0.0
for n, s in g.SPECS.items():
    for a in s["amp"]:
        v = 1 + a * np.cos(2 * np.pi * h / 24)
        worst = max(worst, max(v[k:k + 601].max() / v[k:k + 601].min() for k in range(0, 24 * 600, 5)))
P(f"time-of-day shape: largest/smallest within any hour at most {worst:.3f} (stated 1.8)")
for n, s in g.SPECS.items():
    sd, tau, form = s["level"]["sd"], s["level"]["tau"], s["level"]["form"]
    ratio = np.sqrt(np.exp(sd * sd) - 1)
    if form == "logou":
        kap = sd * sd * np.exp(sd * sd) / (np.exp(sd * sd) - 1)
        corr = f"log-OU slope at 0 = {kap / tau * 1200:.3f}/1200 (convex)"
    else:
        corr = f"switch rate {1200 / tau:.3f}/1200"
    P(f"{n:17s} level {form:10s} SD/mean {ratio:.3f} (stated <= 0.8); {corr} (stated <= 1/1200); "
      f"c {min(s['c'])}-{max(s['c'])}, gamma {min(s['g'])}-{max(s['g'])}, seg {s['seg']}, kmin {s['kmin']}")
(Path(__file__).resolve().parent / "facts.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
print("\n".join(out))

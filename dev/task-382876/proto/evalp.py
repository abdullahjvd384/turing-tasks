import json, sys
import numpy as np
for f in sys.argv[1:]:
    r = json.load(open(f)); nm = f.replace("\\", "/").split("/")[-1].split("_")[0]
    t = json.load(open(f"data/{nm}/truth.json"))
    dB0 = np.array(r["B0"]) - t["B0"]; dB1 = np.array(r["B1"]) - t["B1"]
    print(f"{f:30s} dB0={np.max(np.abs(dB0)):.3f} dB1={np.max(np.abs(dB1)):.3f} dR={r['R'] - t['R']:+.3f} "
          f"df={np.max(np.abs(np.array(r['f']) - t['f'])):.3f}  c={r['c']} g={r['gamma']}")

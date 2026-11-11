import json, sys, glob, os
import numpy as np
rows = []
for f in sorted(glob.glob("res/*.json")):
    b, m = os.path.basename(f)[:-5].split("_", 1)
    r = json.load(open(f)); tr = json.load(open(f"data/{b}/truth.json"))
    dB = np.abs(np.array(r["B"]) - np.array(tr["B"])).max()
    da = r["alpha"] - tr["alpha"]; df = np.abs(np.array(r["f"]) - np.array(tr["f"])).max()
    print(f"{b} {m:9s} max|dB|={dB:.3f} dalpha={da:+.3f} max|df|={df:.3f} secs={r.get('secs')} kc={r['kc']} fol={r['follower_share']:.3f}")

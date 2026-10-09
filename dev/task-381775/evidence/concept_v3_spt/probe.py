"""Bias / spread of the three estimators under each nuisance (replicated)."""
import json
import sys
import time

import numpy as np

import est as Es
import est2 as E2
import gen as Ge

NUIS = {"none": {}, "confine": {"confine": dict(lam=3.0)}, "drift": {"drift": dict(amp=0.05, period=4.0)},
        "bleach": {"bleach": dict(tau=60.0)}, "blink": {"blink": dict(p=0.2)}}
if __name__ == "__main__":
    which, alpha, reps, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    over = json.loads(sys.argv[5]) if len(sys.argv) > 5 else None
    nu = NUIS[which] if over is None else over
    rng = np.random.default_rng(seed)
    for r in range(reps):
        t0 = time.time()
        tr = Ge.dataset(rng, alpha, **nu)
        trp = [(i, idx, x - (x[-1] - x[0]) / max(idx[-1] - idx[0], 1) * (idx - idx[0]),
                y - (y[-1] - y[0]) / max(idx[-1] - idx[0], 1) * (idx - idx[0])) for i, idx, x, y in tr]   # per-trajectory drift removal
        e = dict(textbook=Es.textbook(tr, 0.02), careful=Es.careful(tr, 0.02, 0.8),
                 careful_ptdrift=Es.careful(trp, 0.02, 0.8), reference=E2.reference(tr, 0.02, 0.8))
        print(json.dumps({"nuis": which, "alpha": alpha, "rep": r, **{k: round(v - alpha, 4) for k, v in e.items()},
                          "sec": round(time.time() - t0)}), flush=True)

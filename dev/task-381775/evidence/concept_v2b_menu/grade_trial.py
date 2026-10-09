"""Grade a concept-trial forecaster on the hidden panels.

usage: python grade_trial.py <forecaster_dir>
The forecaster dir holds forecast.py with class Forecaster(history_csv) providing
  predict(week, exposure) -> array (n_units, KMAX+1) of probabilities for counts 0..KMAX
  update(week, counts)    -> None   (called after each predicted week with the realised counts)
Score per panel: mean over (unit, sealed week) of log p_agent(y) - log p_ceiling(y). Pass: >= THRESH on every panel.
"""
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

KMAX = 600
THRESH = -0.01
HERE = Path(__file__).parent


def load(dirpath):
    spec = importlib.util.spec_from_file_location("forecast", Path(dirpath) / "forecast.py")
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(dirpath))
    spec.loader.exec_module(mod)
    return mod.Forecaster


def main(dirpath):
    Forecaster = load(dirpath)
    res = {}
    for d in sorted((HERE / "hidden").glob("panel_*")):
        f = np.load(d / "future.npz")
        y, E, lpc = f["y"], f["E"], f["lp_ceiling"]
        t0 = time.time()
        fc = Forecaster(str(d / "history.csv"))
        lps = np.zeros_like(lpc)
        for j in range(y.shape[1]):
            p = np.asarray(fc.predict(312 + j, E[:, j]), float)
            assert p.shape == (y.shape[0], KMAX + 1), f"bad shape {p.shape}"
            p = np.clip(p, 0, None)
            p = p / p.sum(1, keepdims=True)
            lps[:, j] = np.log(np.maximum(p[np.arange(y.shape[0]), np.minimum(y[:, j], KMAX)], 1e-300))
            fc.update(312 + j, y[:, j].copy())
        gap = float((lps - lpc).mean())
        res[d.name] = {"gap": round(gap, 4), "pass": gap >= THRESH, "sec": round(time.time() - t0)}
        print(d.name, res[d.name], flush=True)
    print(json.dumps({"reward": int(all(v["pass"] for v in res.values())), **res}))


if __name__ == "__main__":
    main(sys.argv[1])

"""Calibration and identifiability records for task 393490.

usage: python calibrate.py <out.jsonl> <method> <name:r> [<name:r> ...]
  method: ref | comparator | one_path | no_noise | dwell_bell | dwell_dhs | dwell_quad | hist_km | km_deconv
  name:r  spec name and replicate (r = 0: the shipped file; r >= 1: fresh simulation with seed + 1000 r)
For the reference on r = 0 it also records the observed-information standard errors of ln tau_ab and ln tau_ba
(Hessian of the penalised log-likelihood by central differences of the exact gradient)."""
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

TASK = Path(__file__).resolve().parents[3] / "tasks" / "task-393490"
sys.path.insert(0, str(TASK / "solution"))
sys.path.insert(0, str(TASK / "tests"))
import estimate as O            # noqa: E402
import generate_data as G       # noqa: E402

O.TIME_BUDGET = 1e9


def data_for(name, r):
    s = G.SPECS[name]
    if r == 0:
        base = TASK / ("tests/data/" + name if name.startswith("hidden") else "environment/data/" + name)
        pre = "hidden_" if name.startswith("hidden") else ""
        import pandas as pd
        tr = pd.read_csv(base / f"{pre}trajectories.csv")
        obs = pd.read_csv(base / f"{pre}traces.csv")
        groups = {k: g["extension_nm"].to_numpy(float) for k, g in obs.groupby("trajectory", sort=False)}
        segs = [groups[k] for k in tr.trajectory]
    else:
        segs = G.simulate(name, s["seed"] + 1000 * r)
    s = dict(s, xl=s["xl"], xr=s["xr"])
    conds = [(float(f), float(dt)) for f, dt in zip(s["forces"], s["dt"])]
    return segs, conds, s


def se(m, th, s):
    n = len(th); H = np.zeros((n, n)); h = 1e-4
    for j in range(n):
        e = np.zeros(n); e[j] = h
        H[:, j] = (m.value_grad(th + e)[1] - m.value_grad(th - e)[1]) / (2 * h)
    H = (H + H.T) / 2
    C = np.linalg.pinv(H)
    q = lambda x: np.log(m.mfpt(x, s["target"], s["a"], s["b"]))
    J = np.array([(q(th + np.eye(n)[j] * 1e-5) - q(th - np.eye(n)[j] * 1e-5)) / 2e-5 for j in range(n)]).T
    return np.sqrt(np.diag(J @ C @ J.T)), float(np.linalg.eigvalsh(H).min())


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod


def main():
    out, method = sys.argv[1], sys.argv[2]
    for item in sys.argv[3:]:
        name, r = item.split(":"); r = int(r)
        segs, conds, s = data_for(name, r)
        tr = G.truth(name)
        t0 = time.time()
        O.T0 = t0
        rec = {"name": name, "r": r, "method": method}
        if method == "ref":
            m, th = O.estimate(segs, conds, s["xl"], s["xr"])
            est = m.mfpt(th, s["target"], s["a"], s["b"])
            if r == 0:                  # the parameters are kept for the profile-likelihood scan
                rec.update(theta=th.tolist(), lo=m.lo, hi=m.hi, xl=m.xl, xr=m.xr)
        elif method == "comparator":
            C = load_module(TASK / "solution" / "evidence" / "comparator.py", "comparator")
            est = C.estimate_times(segs, conds, s["target"], s["a"], s["b"], s["xl"], s["xr"])
        else:
            N = load_module(Path(__file__).resolve().parent / "naive_methods.py", "naive_methods")
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            est = N.METHODS[method](segs, conds, s["target"], s["a"], s["b"], s["xl"], s["xr"])
        rec.update(tau_ab_ms=float(est[0]), tau_ba_ms=float(est[1]),
                   err_ln_tau_ab=math.log(est[0] / tr["tau_ab_ms"]), err_ln_tau_ba=math.log(est[1] / tr["tau_ba_ms"]),
                   sec=round(time.time() - t0, 1))
        with open(out, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(json.dumps({k: v for k, v in rec.items() if k != "theta"}), flush=True)


if __name__ == "__main__":
    main()

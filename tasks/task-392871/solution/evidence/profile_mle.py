"""Adds the maximum-likelihood pair of day factors to each profile scan (profile_day_effects.py). The reference
is fitted with free check-in and check-out factors; the pair it finds is then evaluated with the same
fixed-factor fit as the grid, so the profile regions are measured from the continuous minimum, not from the
best grid pair. Appends one record tagged "mle" to logs/profile_<hidden_k>.jsonl.
usage: python profile_mle.py <hidden_k> [...]"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import profile_day_effects as P  # noqa: E402


def run(name):
    d, TB = P.load(name)
    _, med_free, q95_free, st = P.E.fit_structure(d, TB, (0, 2))
    th = (st["theta"][0], st["theta"][2])
    start = np.concatenate([st["a"], st["beta"]])
    pen, nll, med, q95, _ = P.fixed_fit(d, TB, th, start)
    t = P.GT[name]
    rec = {"file": name, "c_in": float(np.exp(th[0])), "c_out": float(np.exp(th[1])), "mle": True,
           "pen_obj": pen, "nll": nll, "median": med, "q95": q95,
           "err_median": med - t["median"], "err_q95": q95 - t["q95"],
           "free_fit_err_median": med_free - t["median"], "free_fit_err_q95": q95_free - t["q95"]}
    (HERE / "logs").mkdir(exist_ok=True)
    with open(HERE / "logs" / f"profile_{name}.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(rec, flush=True)


if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool(min(3, len(sys.argv) - 1)) as pool:
        pool.map(run, sys.argv[1:])

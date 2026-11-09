"""Kill-fast round 1: missing fraction, complete-information fit, naive fit on the recorded catalog."""
import json
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from sim import simulate, mean_prod  # noqa: E402
import fit_naive  # noqa: E402

SPECS = {
    "a": dict(T=3650.0, mu0=3.0, n=0.60, alpha=1.6, beta=2.30, mmax=5.0, c=0.005, p=1.15, tt=100.0,
              level=dict(form="jump", sd=0.6, tau=30.0), delta=4.0, kappa=0.75),
    "b": dict(T=3650.0, mu0=3.0, n=0.65, alpha=1.9, beta=2.30, mmax=5.0, c=0.003, p=1.20, tt=100.0,
              level=dict(form="logou", sd=0.6, tau=40.0), delta=3.8, kappa=0.8),
    "c": dict(T=3650.0, mu0=3.5, n=0.55, alpha=1.4, beta=2.20, mmax=5.0, c=0.01, p=1.10, tt=100.0,
              level=dict(form="none", sd=0.0, tau=1.0), delta=4.2, kappa=0.7),
}


def main(name, seed):
    s = dict(SPECS[name])
    K = s["n"] / mean_prod(s["alpha"], s["beta"], s["mmax"])
    t0 = time.time()
    d = simulate(seed, s["T"], s["mu0"], K, s["alpha"], s["beta"], s["mmax"], s["c"], s["p"], s["tt"],
                 s["level"], s["delta"], s["kappa"])
    rec = d["rec"]
    out = dict(name=name, seed=seed, N=int(d["t"].size), Nrec=int(rec.sum()), Nmiss=int((~rec).sum()),
               mmax_obs=float(d["m"].max()), n_true=s["n"], alpha=s["alpha"], c=s["c"], p=s["p"],
               bgfrac_true=float(np.mean(d["parent"] < 0)),
               bgfrac_rec_true=float(np.mean(d["parent"][rec] < 0)), sim_s=time.time() - t0)
    t1 = time.time()
    fc = fit_naive.fit(d["t"], d["m"], s["T"], s["tt"], s["mmax"])
    out["complete"] = fc
    fr = fit_naive.fit(d["t"][rec], d["m"][rec], s["T"], s["tt"], s["mmax"])
    out["naive"] = fr
    out["fit_s"] = time.time() - t1
    print(json.dumps(out))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))

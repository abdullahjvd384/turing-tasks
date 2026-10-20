"""Finite-sample identifiability of the scored quantiles on the real hidden files, version 3 (profile likelihood;
rule in CLAUDE.md "Finite-sample identifiability of every hidden file").

For each hidden file and each scored quantile the reference model (solution/estimate.py: every relative-risk factor
of the stated class free, latency sieve, exposure-intensity curve, the route- and lag-specific claim-delay
distributions) is refitted with the latent-period CDF pinned to q at truth - tolerance and at truth + tolerance
(penalty PIN (F(x) - q)^2); everything else is maximised, starting from the free fit and from the pinned
lognormal-start fit (the better of the two is kept). A boundary is ok if both the unpenalised negative
log-likelihood and the penalised objective (pin term excluded) are at least 3.0 units worse than the free fit
(the 2-df 95% threshold).

usage: python profile_quantiles.py <estimate.py> <hidden_dir> <ground_truth.json> <tol_median> <tol_q95> [hidden_k ...]"""
import importlib.util
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

PIN = 1.0e6
EST, HID, GT = sys.argv[1], Path(sys.argv[2]), json.loads(Path(sys.argv[3]).read_text())
TOL = {"median": float(sys.argv[4]), "q95": float(sys.argv[5])}
Q = {"median": 0.5, "q95": 0.95}


def ref():
    s = importlib.util.spec_from_file_location("ref_est", EST)
    R = importlib.util.module_from_spec(s)
    s.loader.exec_module(R)
    return R


def job(name):
    R = ref()
    d = R.load_data(HID / name, "hidden_")
    med, q95, m, p = R.fit(d)
    m0 = R.Model(d, kappa=False)
    ln = m0.fit_lognormal()
    x_ln = m.start(np.concatenate([ln, np.zeros(m.npos)]))
    free_val, _, free_nll = m.sieve_obj(p)
    out = [f"{name}: free fit median {med - GT[name]['median']:+.3f}, q95 {q95 - GT[name]['q95']:+.3f}"]
    ok = True
    for key in ("median", "q95"):
        for sgn in (-1, 1):
            x = GT[name][key] + sgn * TOL[key]
            pin = (m.basis(x)[0], Q[key], PIN)
            best = None
            for x0 in (p, x_ln):
                pp, _, _ = m.fit_sieve(x0, pin)
                val, _, nll = m.sieve_obj(pp)
                if best is None or val < best[0]:
                    best = (val, nll, pp)
            val, nll, pp = best
            dn, dp = nll - free_nll, val - free_val
            good = dn >= 3.0 and dp >= 3.0
            ok &= good
            out.append(f"   {key} pinned at truth {sgn * TOL[key]:+.2f} = {x:.3f} (CDF there {m.cdf(pp, x):.4f}): "
                       f"nll {dn:+.2f}, penalised {dp:+.2f}  {'ok' if good else 'FAIL'}")
    return name, ok, "\n".join(out)


if __name__ == "__main__":
    names = sys.argv[6:] or [f"hidden_{k}" for k in range(1, 7)]
    with Pool(min(4, len(names))) as pool:
        res = pool.map(job, names)
    for _, _, txt in res:
        print(txt)
    bad = [n for n, ok, _ in res if not ok]
    print("ALL FILES PASS" if not bad else "FAIL: " + ", ".join(bad))

"""Complete-information wall: true roles, parents and decisions known. Compare exposure models for B and q."""
import json
import sys

import os
import numpy as np
DATA = os.environ.get("DATA", "data")

sys.path.insert(0, ".")
from gen import BENCH, D, lomax_cdf, legs_mean  # noqa: E402

for name in sys.argv[1:]:
    spec = BENCH[name]
    z = np.load(f"{DATA}/{name}/latent.npz")
    tr = json.load(open(f"{DATA}/{name}/truth.json"))
    t, inst, dec, par, sup, o = z["t"], z["inst"], z["dec"], z["parent"], z["sup"], z["order"]
    # parent indices refer to simulation order; map to the saved (sorted) order
    inv = np.empty_like(o); inv[o] = np.arange(o.size)
    par = np.where(par >= 0, inv[np.maximum(par, 0)], -1)
    T = spec["days"] * 86400.0
    # child counts (evoked primaries) by (child inst, parent inst)
    ch = par >= 0
    N = np.zeros((D, D)); np.add.at(N, (inst[ch], inst[par[ch]]), 1)
    # survival times: true (decision-level), last-print (next trade on same instrument), none
    nxt = np.full(t.size, np.inf)
    for j in range(D):
        idx = np.flatnonzero(inst == j)
        nxt[idx[:-1]] = t[idx[1:]]
    exp_true = np.zeros(D); exp_lp = np.zeros(D); exp_lin = np.zeros(D)
    q_lp = np.zeros(D)
    for j in range(D):
        s = inst == j
        c, g = spec["c"][j], spec["g"][j]
        Gt = lomax_cdf(np.minimum(sup[s], T) - t[s], c, g)
        Gl = lomax_cdf(np.minimum(nxt[s], T) - t[s], c, g)
        Gn = lomax_cdf(T - t[s], c, g)
        exp_true[j], exp_lp[j], exp_lin[j] = Gt.sum(), Gl.sum(), Gn.sum()
        q_lp[j] = np.mean(1 - lomax_cdf(nxt[s] - t[s], c, g))
    Bt = np.asarray(spec["B"])
    M = legs_mean(spec["burst"]) * np.asarray(spec["burst"]["mix"]).T
    for lab, ex in (("true", exp_true), ("lastprint", exp_lp), ("linear", exp_lin)):
        Bh = N / ex[None, :]
        A = (np.eye(D) + M) @ Bh
        At = np.asarray(tr["branching_matrix"])
        rho = max(abs(np.linalg.eigvals(A)))
        print(f"{name} {lab:9s} maxAerr={np.abs(A - At).max():.3f} rho={rho:.3f} (true {tr['spectral_radius']:.3f}) "
              f"colB ratio={np.round(Bh.sum(0) / Bt.sum(0), 3)}")
    print(f"{name} q_true={np.round(tr['abandoned_share'], 3)} q_lastprint={np.round(q_lp, 3)} "
          f"f={np.round(tr['endogenous_fraction'], 3)} n={tr['n_trades']} legs={np.round(tr['leg_share'], 3)}")

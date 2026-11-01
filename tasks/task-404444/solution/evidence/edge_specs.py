"""Class-edge stress datasets (identifiability attack at the edge of the stated class; dev only, never shipped).
edge_1: every kernel scale at the lower bound c = 2 s, gamma at both bounds, uniform co-evoked delays, the least
        bursty cluster law (n = 1 + Poisson(0.3)), Markov-jump level at the stated correlation bound (tau = 1200 s)
        with a wide spread (log-sd 0.9) and the cap raised so that the normalised level reaches about 2.5, and
        rho(A) = 0.35 near the stated bound 0.36 (largest local branching about 0.88).
edge_2: the same kernel edge with the co-evoked delays piled up at the end of the window (beta(4, 1)), large
        clusters (geometric, mean 3), log-OU level with tau = 1200 kappa(0.8) (slope of the correlation at the bound).
usage: python edge_specs.py <out_root>
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))

import generate_data as G  # noqa: E402

sd = 0.8
kappa = sd * sd * np.exp(sd * sd) / (np.exp(sd * sd) - 1)
G.SPECS["edge/edge_1"] = dict(seed=9201, A=[[.30, .03, .02], [.03, .30, .02], [.02, .03, .30]], c=[2, 2, 2], g=[.4, .9, .4],
                              m=[.0020, .0019, .0020], amp=[.9, .9, .9], peak=[15, 15, 15],
                              level=dict(form="jump", sd=.9, tau=1200, cap=3.2),
                              cm=dict(p=.6, law="poisson", nu=.3, mix=G._mix(.6), delay="unif"))
G.SPECS["edge/edge_2"] = dict(seed=9202, A=[[.30, .05, .00], [.05, .28, .03], [.00, .05, .30]], c=[2, 2, 2], g=[.9, .4, .65],
                              m=[.0018, .0018, .0018], amp=[.6, .6, .6], peak=[14, 16, 18],
                              level=dict(form="logou", sd=sd, tau=float(np.ceil(1200 * kappa)), cap=2.9),
                              cm=dict(p=.3, law="geom", nmean=3.0, mix=G._mix(.7), delay="beta", a=4.0, b=1.0))
root = Path(sys.argv[1])
for name in ("edge/edge_1", "edge/edge_2"):
    for k in (0,):
        rec = G.run_one(name, root / f"{name.split('/')[1]}_k{k}", k)
        print(name, k, rec["n_calls"], round(rec["spectral_radius"], 3), np.round(rec["response_fraction"], 3),
              np.round(rec["coevoked_share"], 3), "Lmax", rec.get("level_max"))

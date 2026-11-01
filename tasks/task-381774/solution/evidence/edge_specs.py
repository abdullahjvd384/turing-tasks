"""Class-edge stress datasets (identifiability attack at the edge of the stated class; dev only, never shipped).
edge_1: every kernel scale at the lower bound c = 2 s (the unrecorded species too, gamma 0.9: its children
        crowd into the co-evoked window), the fewest children per unrecorded call (A[i][3] = 0.2, the stated
        bound), uniform co-evoked delays, the least bursty cluster law (1 + Poisson(0.3)), Markov-jump level at
        the stated correlation bound (tau = 1200 s) and spread bound (CV 0.90, log-sd 0.77).
edge_2: the slowest, heaviest unrecorded kernel (c = 20 s, gamma 0.4: children spread over minutes, the scale
        of the level), A[i][3] at the lower bound, co-evoked delays piled up at the end of the window
        (beta(4, 1)), large clusters (geometric, mean 3), log-OU level with tau = 1200 kappa(0.77).
edge_3: the most children per unrecorded call (A[i][3] = 1.0) with the fastest unrecorded kernel (c = 2 s,
        gamma 0.4), recorded kernels at c = 20 s.
usage: python edge_specs.py <out_root>
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))   # shipped copy (solution/evidence/)
import generate_data as G  # noqa: E402

sd = 0.77
kappa = sd * sd * np.exp(sd * sd) / (np.exp(sd * sd) - 1)
G.SPECS["edge/edge_1"] = dict(seed=9101, A=[[.35, .10, .05], [.10, .30, .05], [.05, .10, .35]], c=[2, 2, 2], g=[.4, .9, .4],
                              m=[.0014, .0013, .0014], amp=[.9, .9, .9], peak=[15, 15, 15],
                              level=dict(form="jump", sd=sd, tau=1200),
                              cm=dict(p=.6, law="poisson", nu=.3, mix=G._mix(.6), delay="unif"),
                              un=dict(mu=.0025, B=[.2, .2, .2], c=2, g=.9))
G.SPECS["edge/edge_2"] = dict(seed=9102, A=[[.40, .05, .00], [.05, .35, .05], [.00, .10, .40]], c=[2, 2, 2], g=[.9, .4, .65],
                              m=[.0012, .0012, .0012], amp=[.6, .6, .6], peak=[14, 16, 18],
                              level=dict(form="logou", sd=sd, tau=float(np.ceil(1200 * kappa))),
                              cm=dict(p=.3, law="geom", nmean=3.0, mix=G._mix(.7), delay="beta", a=4.0, b=1.0),
                              un=dict(mu=.0025, B=[.2, .2, .2], c=20, g=.4))
G.SPECS["edge/edge_3"] = dict(seed=9103, A=[[.30, .10, .00], [.05, .25, .05], [.00, .10, .30]], c=[20, 20, 20], g=[.4, .9, .6],
                              m=[.0011, .0011, .0011], amp=[.7, .7, .7], peak=[15, 15, 15],
                              level=dict(form="semimarkov", sd=.6, tau=1500),
                              cm=dict(p=.3, law="fixed", nmax=4, mix=G._mix(.7), delay="exp", scale=.5),
                              un=dict(mu=.0010, B=[1.0, 1.0, 1.0], c=2, g=.4))
root = Path(sys.argv[1])
for name in ("edge/edge_1", "edge/edge_2", "edge/edge_3"):
    for k in (0, 1):
        rec = G.run_one(name, root / f"{name.split('/')[1]}_k{k}", k)
        print(name, k, rec["n_calls"], round(rec["spectral_radius"], 3), np.round(rec["response_fraction"], 3),
              np.round(rec["coevoked_share"], 3), np.round(rec["unrecorded_child_share"], 3))

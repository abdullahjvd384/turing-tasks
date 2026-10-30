"""Class-edge stress datasets (identifiability attack at the edge of the stated class; dev only, never shipped).
edge_1: every kernel scale at the lower bound c = 2 s, gamma at both bounds, uniform burst delays, the least
        bursty law (n = 1 + Poisson(0.3) later trades in 60 % of decisions), Markov-jump level at the stated
        correlation bound (tau = 1200 s) and spread bound (CV 0.90, log-sd 0.77).
edge_2: the same kernel edge with the burst delays piled up at the end of the window (beta(4, 1)), large
        bursts (geometric, mean 3), log-OU level with tau = 1200 kappa(0.77) (slope at the bound).
usage: python edge_specs.py <out_root>
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks" / "task-393492" / "tests"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))   # shipped copy (solution/evidence/)
import generate_data as G  # noqa: E402

sd = 0.77
kappa = sd * sd * np.exp(sd * sd) / (np.exp(sd * sd) - 1)
G.SPECS["edge/edge_1"] = dict(seed=9201, B=[[.25, .07, .04], [.07, .22, .04], [.04, .07, .25]], c=[2, 2, 2], g=[.4, .9, .4],
                              m=[.0011, .0010, .0011], amp=[.9, .9, .9], peak=[15, 15, 15],
                              level=dict(form="jump", sd=sd, tau=1200),
                              burst=dict(p=.6, law="poisson", nu=.3, mix=G._mix(.6), delay="unif"))
G.SPECS["edge/edge_2"] = dict(seed=9202, B=[[.28, .04, .00], [.04, .25, .04], [.00, .07, .28]], c=[2, 2, 2], g=[.9, .4, .65],
                              m=[.0010, .0010, .0010], amp=[.6, .6, .6], peak=[14, 16, 18],
                              level=dict(form="logou", sd=sd, tau=float(np.ceil(1200 * kappa))),
                              burst=dict(p=.3, law="geom", nmean=3.0, mix=G._mix(.7), delay="beta", a=4.0, b=1.0))
root = Path(sys.argv[1])
for name in ("edge/edge_1", "edge/edge_2"):
    for k in (0, 1):
        rec = G.run_one(name, root / f"{name.split('/')[1]}_k{k}", k)
        print(name, k, rec["n_trades"], round(rec["spectral_radius"], 3), np.round(rec["endogenous_fraction"], 3), np.round(rec["burst_share"], 3))

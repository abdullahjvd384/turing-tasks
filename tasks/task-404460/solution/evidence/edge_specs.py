"""Class-edge stress datasets (identifiability attack at the edge of the stated class; dev only, never shipped).
edge_1: every kernel scale at the lower bound c = 2 s, gamma at both bounds, uniform burst delays, the least
        bursty law (n = 1 + Poisson(0.3) later trades), the sharpest inheritance with exogenous bursts rare
        (pi = 0.03 / 0.02 / 0.90: the burst laws are learnt almost only from evoked bursts), Markov-jump level at
        the stated correlation bound (tau = 1200 s) and spread bound (CV 0.90, log-sd 0.77).
edge_2: the same kernel edge with the burst delays piled up at the end of the window (beta(4, 1)), the burst size
        at the stated variance bound (geometric, mean 3.7, variance 9.99), weak inheritance (pi = 0.20 / 0.15 /
        0.50), log-OU level with tau = 1200 kappa(0.77) (slope at the bound).
usage: python edge_specs.py <out_root> [--analytic]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks" / "task-404460" / "tests"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))   # shipped copy (solution/evidence/)
import generate_data as G  # noqa: E402

sd = 0.77
kappa = sd * sd * np.exp(sd * sd) / (np.exp(sd * sd) - 1)
G.SPECS["edge/edge_1"] = dict(seed=9601, B=[[.14, .04, .03], [.04, .12, .03], [.03, .04, .14]], c=[2, 2, 2], g=[.4, .9, .4],
                              m=[.0029, .0027, .0029], amp=[.9, .9, .9], peak=[15, 15, 15],
                              level=dict(form="jump", sd=sd, tau=1200),
                              burst=dict(pi=[.03, .02, .90], law="poisson", nu=.3, mix=G._mix(.6), delay="unif"))
G.SPECS["edge/edge_2"] = dict(seed=9602, B=[[.20, .03, .00], [.03, .18, .03], [.00, .05, .20]], c=[2, 2, 2], g=[.9, .4, .65],
                              m=[.0013, .0013, .0013], amp=[.6, .6, .6], peak=[14, 16, 18],
                              level=dict(form="logou", sd=sd, tau=float(np.ceil(1200 * kappa))),
                              burst=dict(pi=[.20, .15, .50], law="geom", nmean=3.7, mix=G._mix(.7), delay="beta", a=4.0, b=1.0))
if __name__ == "__main__":
    names = ("edge/edge_1", "edge/edge_2")
    if "--analytic" in sys.argv:
        for name in names:
            s = G.SPECS[name]
            lam, A = G.stationary(s)
            K = G.next_generation(s)
            print(name, "R", round(float(max(abs(np.linalg.eigvals(K)))), 3), "trade-weighted",
                  round(float(max(abs(np.linalg.eigvals(A)))), 3), "trades ~", int(lam.sum() * G.T_END),
                  "var n", G.burst_var(s["burst"]))
        sys.exit()
    root = Path(sys.argv[1])
    for name in names:
        for k in (0, 1):
            rec = G.run_one(name, root / f"{name.split('/')[1]}_k{k}", k)
            print(name, k, rec["n_trades"], round(rec["reflexivity_index"], 3), np.round(rec["endogenous_fraction"], 3))

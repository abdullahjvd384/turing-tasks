"""Class-edge stress datasets for anticipated-block-reflexivity (identifiability attack at the edge of the stated
class; never shipped as graded data).
edge_1: every kernel scale at the lower bound c = 2 s (largest reaction mass inside the burst window and nearest
        the anticipation window), gamma at both bounds; the least bursty law (1 + Poisson(0.3) legs in 30 % of
        decisions: few blocks); the heaviest anticipation count the mean bound allows (geometric, mean 2.5,
        variance 8.75) with the leads piled up at the 2-s floor (beta(1, 6)); Markov-jump level at the stated
        correlation bound (tau = 1200 s) and spread bound (CV 0.90, log-sd 0.77).
edge_2: the same kernel edge; large bursts (geometric, mean 3, delays piled at the end of the window, beta(4, 1));
        anticipation leads piled up at the 60-s cap (beta(6, 1)), Poisson mean 1.5, mostly on other instruments of
        the block (same instrument 0.50); log-OU level with tau = 1200 kappa(0.77) (slope at the bound).
edge_3: edge_1 with the level away from its bounds (Markov jump, log-sd 0.6, tau 2400 s).
usage: python edge_specs.py <out_root>
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
import generate_data as G  # noqa: E402

sd = 0.77
kappa = sd * sd * np.exp(sd * sd) / (np.exp(sd * sd) - 1)
mixA = [[.60, .25, .15], [.20, .60, .20], [.15, .25, .60]]
G.SPECS["edge/edge_1"] = dict(seed=9301, B=[[.25, .07, .04], [.07, .22, .04], [.04, .07, .25]], c=[2, 2, 2], g=[.4, .9, .4],
                              m=[.0011, .0010, .0011], amp=[.9, .9, .9], peak=[15, 15, 15],
                              level=dict(form="jump", sd=sd, tau=1200),
                              burst=dict(p=.30, law="poisson", nu=.3, delay="unif", mix=mixA),
                              antic=dict(law="geom", mu=2.5, lead="beta", a=1.0, b=6.0,
                                         mix=[[.65, .20, .15], [.15, .65, .20], [.20, .15, .65]]))
G.SPECS["edge/edge_2"] = dict(seed=9302, B=[[.28, .04, .00], [.04, .25, .04], [.00, .07, .28]], c=[2, 2, 2], g=[.9, .4, .65],
                              m=[.00085, .00085, .00085], amp=[.6, .6, .6], peak=[14, 16, 18],
                              level=dict(form="logou", sd=sd, tau=float(np.ceil(1200 * kappa))),
                              burst=dict(p=.30, law="geom", nmean=3.0, delay="beta", a=4.0, b=1.0, mix=mixA),
                              antic=dict(law="poisson", mu=1.5, lead="beta", a=6.0, b=1.0,
                                         mix=[[.50, .25, .25], [.25, .50, .25], [.25, .25, .50]]))
G.SPECS["edge/edge_3"] = dict(G.SPECS["edge/edge_1"], level=dict(form="jump", sd=.6, tau=2400))
if __name__ == "__main__":
    root = Path(sys.argv[1])
    for name in ("edge/edge_1", "edge/edge_2", "edge/edge_3"):
        for k in (0, 1):
            rec = G.run_one(name, root / f"{name.split('/')[1]}_k{k}", k)
            print(name, k, rec["n_trades"], round(rec["spectral_radius"], 3), np.round(rec["endogenous_fraction"], 3),
                  np.round(rec["anticipatory_fraction"], 3), "antic var", round(rec["antic_variance"], 2))

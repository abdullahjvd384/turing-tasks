"""Class-edge stress datasets for anticipated-block-reflexivity (identifiability attack at the edge of the stated
class; never shipped as graded data).
edge_1: every kernel scale at the lower bound c = 2 s (largest reaction mass inside the burst window and nearest
        the anticipation window), gamma at both bounds; the least bursty law (1 + Poisson(0.3) legs in 30 % of
        decisions: few blocks); the heaviest anticipation count the mean bound allows (geometric, mean 2.5,
        variance 8.75) with the leads piled up at the 2-s floor (beta(1, 6)); level at the stated spread bound (CV
        0.90, total log-sd 0.77) with a strong common factor (log-sd 0.65 common, 0.413 instrument: 71 % of the
        log-variance shared), both Markov-jump factors at the stated correlation bound (tau = 1200 s).
edge_2: the same kernel edge; large bursts (geometric, mean 3, delays piled at the end of the window, beta(4, 1));
        anticipation leads piled up at the 60-s cap (beta(6, 1)), Poisson mean 1.5, mostly on other instruments of
        the block (same instrument 0.50); level at the spread bound with a weak common factor (log-sd 0.40 common,
        0.658 instrument: 27 % shared), both log-OU factors at the correlation bound (tau = 1600 kappa(sd)).
edge_3: edge_1 with the level away from its bounds (Markov-jump factors, log-sd 0.45 common / 0.40 instrument,
        tau 2400 s).
usage: python edge_specs.py <out_root>
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
import generate_data as G  # noqa: E402

def kappa(sd):
    return sd * sd * np.exp(sd * sd) / (np.exp(sd * sd) - 1)


SD_TOT = 0.77
mixA = [[.60, .25, .15], [.20, .60, .20], [.15, .25, .60]]
G.SPECS["edge/edge_1"] = dict(seed=9301, B=[[.25, .07, .04], [.07, .22, .04], [.04, .07, .25]], c=[2, 2, 2], g=[.4, .9, .4],
                              m=[.0011, .0010, .0011], amp=[.9, .9, .9], peak=[15, 15, 15],
                              level=dict(common=dict(form="jump", sd=.65, tau=1200),
                                         idio=dict(form="jump", sd=round(float(np.sqrt(SD_TOT ** 2 - .65 ** 2)), 3),
                                                   tau=1200)),
                              burst=dict(p=.30, law="poisson", nu=.3, delay="unif", mix=mixA),
                              antic=dict(law="geom", mu=2.5, lead="beta", a=1.0, b=6.0,
                                         mix=[[.65, .20, .15], [.15, .65, .20], [.20, .15, .65]]))
G.SPECS["edge/edge_2"] = dict(seed=9302, B=[[.28, .04, .00], [.04, .25, .04], [.00, .07, .28]], c=[2, 2, 2], g=[.9, .4, .65],
                              m=[.00085, .00085, .00085], amp=[.6, .6, .6], peak=[14, 16, 18],
                              level=dict(common=dict(form="logou", sd=.40, tau=float(np.ceil(1600 * kappa(.40)))),
                                         idio=dict(form="logou", sd=round(float(np.sqrt(SD_TOT ** 2 - .40 ** 2)), 3),
                                                   tau=float(np.ceil(1600 * kappa(.658))))),
                              burst=dict(p=.30, law="geom", nmean=3.0, delay="beta", a=4.0, b=1.0, mix=mixA),
                              antic=dict(law="poisson", mu=1.5, lead="beta", a=6.0, b=1.0,
                                         mix=[[.50, .25, .25], [.25, .50, .25], [.25, .25, .50]]))
G.SPECS["edge/edge_3"] = dict(G.SPECS["edge/edge_1"], level=dict(common=dict(form="jump", sd=.45, tau=2400),
                                                                  idio=dict(form="jump", sd=.40, tau=2400)))
if __name__ == "__main__":
    root = Path(sys.argv[1])
    for name in ("edge/edge_1", "edge/edge_2", "edge/edge_3"):
        for k in (0, 1):
            rec = G.run_one(name, root / f"{name.split('/')[1]}_k{k}", k)
            print(name, k, rec["n_trades"], round(rec["spectral_radius"], 3), np.round(rec["endogenous_fraction"], 3),
                  np.round(rec["anticipatory_fraction"], 3), "antic var", round(rec["antic_variance"], 2))

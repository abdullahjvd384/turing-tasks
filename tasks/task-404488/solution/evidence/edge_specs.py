"""Class-edge attack: two specifications at the edges of the stated class, generated with tests/generate_data.py's
simulator (same model), several realisations each; the reference is fitted on them and they enter the tolerance rule.

  edge_1  every c_j = 2 s and gamma_j = 0.9 (the fastest, lightest-tailed delay law allowed: the most reaction mass
          inside the 2-s burst window, where reactions and legs are confused), bursts after half the decisions (the
          stated bound) with geometric counts of mean 3 (at most 12), leg delays piled near 0.01 s, own-instrument
          legs with probability 0.6 (the bound), a Markov-jump level at the spread bound (log-sd 0.77: sd / mean
          0.90) with mean spacing 1200 s (corr = exp(-u/1200) >= 1 - u/1200, the correlation bound itself).
  edge_2  every c_j = 20 s and gamma_j = 0.4 (the slowest, heaviest-tailed law: the most abandonment and the
          longest extrapolation of the delay tail beyond the survival times), spectral radius near the stated
          0.75 bound, bursts after half the decisions (1 + Poisson(2)), own-instrument legs 0.6, a log-OU level at
          the spread bound with correlation time 2400 s (inside the correlation bound at that spread; facts.py).

usage: python edge_specs.py OUT_DIR [--realisations K]   writes OUT_DIR/edge_e_kK/{trades.csv, record.csv, truth.json}
"""
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("gen", os.path.join(HERE, "..", "..", "tests", "generate_data.py"))
G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
R = G.R


def M3(*rows):
    return [list(r) for r in rows]


EDGE = {
    "edge_1": dict(seed=48871, days=30, B=[[.20, .05, .04], [.05, .18, .05], [.04, .06, .20]], c=[2, 2, 2], g=[.9, .9, .9],
                   m=[.0015, .0014, .0016], amp=[.6, .5, .55], peak=[15, 14, 16], level=dict(form="jump", sd=.77, tau=1200),
                   burst=dict(p=.5, law="geom", mean=3.0, mix=M3((.60, .25, .15), (.15, .60, .25), (.25, .15, .60)),
                              delay=R("exp", scale=.1))),
    "edge_2": dict(seed=48872, days=30, B=[[.22, .044, .036], [.036, .19, .051], [.044, .036, .205]], c=[20, 20, 20], g=[.4, .4, .4],
                   m=[.0015, .0016, .0015], amp=[.5, .6, .45], peak=[16, 15, 14], level=dict(form="logou", sd=.77, tau=2400),
                   burst=dict(p=.5, law="poisson", nu=2.0, mix=M3((.60, .20, .20), (.20, .60, .20), (.20, .20, .60)),
                              delay=R("unif"))),
}


def main(out_dir, K):
    G.SPECS.update(EDGE)
    for name in EDGE:
        for k in range(K):
            rec = G.run_one(name, os.path.join(out_dir, f"{name}_k{k}"), k)
            print(f"{name} k={k} trades={rec['n_trades']} rho={rec['spectral_radius']:.3f} "
                  f"f={np.round(rec['endogenous_fraction'], 3)} q={np.round(rec['abandoned_share'], 3)}", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    K = 3
    if "--realisations" in args:
        i = args.index("--realisations"); K = int(args[i + 1]); del args[i:i + 2]
    main(args[0], K)

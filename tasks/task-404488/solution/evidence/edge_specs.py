"""Class-edge attack: three specifications at the edges of the stated class, generated with tests/generate_data.py's
simulator (same model), several realisations each; the reference is fitted on them and they enter the tolerance rule.

  edge_1  every c_j = 2 s and gamma_j = 0.9 (the fastest, lightest-tailed delay law allowed: the most reaction mass
          inside the 2-s burst window, where reactions and legs are confused), bursts after half the decisions (the
          stated bound) with geometric counts of mean 3 (at most 12), leg delays piled near 0.01 s, own-instrument
          legs with probability 0.6 (the bound), a Markov-jump level at the spread bound (log-sd 0.77: sd / mean
          0.90) with mean spacing 1200 s (corr = exp(-u/1200) >= 1 - u/1200, the correlation bound itself).
  edge_2  every c_j = 20 s and gamma_j = 0.4 (the slowest, heaviest-tailed law: the most abandonment and the
          longest extrapolation of the delay tail beyond the survival times), spectral radius 0.719 (the stated
          bound is 0.75), bursts after half the decisions (1 + Poisson(2)), own-instrument legs 0.6, a log-OU level at
          the spread bound with correlation time 2400 s (inside the correlation bound at that spread; facts.py).

  edge_3  edge_1 with exact reading (eps = delta = 0, the lower edge of the misread rates), common share 0.5 and the
          base rates x 0.92 (set once before any fit, to stay under the stated trade-count cap).
Every edge also sets eps and delta (edge_1: 0.5 / 0.15, both bounds; edge_2: 0.5 / 0).

usage: python edge_specs.py OUT_DIR [--realisations K]   (the calibration used K = 4)   writes OUT_DIR/edge_e_kK/{trades.csv, record.csv, truth.json}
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
    "edge_1": dict(seed=48881, days=30, B=[[.20, .05, .04], [.05, .18, .05], [.04, .06, .20]], c=[2, 2, 2], g=[.9, .9, .9],
                   m=[.0015, .0014, .0016], amp=[.6, .5, .55], peak=[15, 14, 16], level=dict(common=dict(form="jump", sd=0.667, tau=1200), idio=dict(form="jump", sd=0.385, tau=1200)),
        recog=dict(eps=0.5, delta=0.15),
                   burst=dict(p=.5, law="geom", mean=3.0, mix=M3((.60, .25, .15), (.15, .60, .25), (.25, .15, .60)),
                              delay=R("exp", scale=.1))),
    "edge_2": dict(seed=48882, days=30, B=[[.22, .044, .036], [.036, .19, .051], [.044, .036, .205]], c=[20, 20, 20], g=[.4, .4, .4],
                   m=[.0015, .0016, .0015], amp=[.5, .6, .45], peak=[16, 15, 14], level=dict(common=dict(form="logou", sd=0.456, tau=2400), idio=dict(form="logou", sd=0.62, tau=2400)),
        recog=dict(eps=0.5, delta=0.0),
                   burst=dict(p=.5, law="poisson", nu=2.0, mix=M3((.60, .20, .20), (.20, .60, .20), (.20, .20, .60)),
                              delay=R("unif"))),
}
EDGE["edge_3"] = dict(EDGE["edge_1"], seed=48883, recog=dict(eps=0.0, delta=0.0),
                      m=[round(0.92 * x, 6) for x in EDGE["edge_1"]["m"]],    # rescaled once before any fit (count cap)
                      level=dict(common=dict(form="jump", sd=round(0.77 * 0.5 ** 0.5, 3), tau=1200),
                                 idio=dict(form="jump", sd=round(0.77 * 0.5 ** 0.5, 3), tau=1200)))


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

"""Class-edge attack (Identifiability): two specifications at the edges of the stated class, generated with the shipped
generator's code. usage: python edge_specs.py GENERATOR.py OUT_DIR [K]   (realisation K: seed + 1000 K)

Both edges put the level at the spread bound: total log-sd sqrt(sC^2 + sD^2) = 0.770, so that the standard deviation
of L_i = C D_i is exactly 0.9 times its mean.
edge_1  sharp kernels (every c_j = 1 s, gamma_j = 0.9), P(D <= 2) = 0.25 exactly (the stated floor), the longer part
        of D piled up at the stated maximum (uniform on [250, 300] s); the larger share of the level on the common
        factor (log-sd 0.60, a Markov jump process with mean spacing 1200 s, at the correlation bound), the type
        factors log-sd 0.483 (semi-Markov, mean regime 1200 s)
edge_2  slow kernels (every c_j = 10 s, gamma_j = 0.4, the heaviest tail), P(D <= 2) = 0.25, the longer part of D on
        [2, 30] s (overlapping the kernel core, where the direction of a pair is hardest to read); the larger share
        on the type factors (log-sd 0.586, common 0.50), both log-OU with tau = 1.4 x 1200 kappa(sigma): the stated
        bound holds for every lag u >= 30 s on the 10-s grid (worst alignment adds up to 10 s to the lag, which a
        factor of at least 4/3 covers)
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

spec_ = importlib.util.spec_from_file_location("gen", sys.argv[1])
gen = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(gen)
out = Path(sys.argv[2]); K = int(sys.argv[3]) if len(sys.argv) > 3 else 0
SIG = float(np.sqrt(np.log(1.0 + 0.9 ** 2)))                      # total log-sd with sd = 0.9 x mean


def kappa(s):
    return s * s * np.exp(s * s) / (np.exp(s * s) - 1.0)


s1c = 0.60; s1d = float(np.sqrt(SIG ** 2 - s1c ** 2))
s2c = 0.50; s2d = float(np.sqrt(SIG ** 2 - s2c ** 2))
EDGE = {
    "edge_1": dict(seed=4911, A=[[.15, .05, .45], [.05, .10, .25], [.30, .20, .05]], c=[1, 1, 1], g=[.9, .9, .9],
                   m=[.0015, .0010, .0012], amp=[.6, .6, .6], peak=[14, 13, 11],
                   level=dict(common=dict(form="jump", sd=s1c, tau=1200.0),
                              idio=dict(form="semimarkov", sd=s1d, tau=1200.0)),
                   audit=dict(w=.25, rt=2.0, form="unif", lo=250.0, hi=300.0)),
    "edge_2": dict(seed=4912, A=[[.10, .10, .30], [.05, .10, .30], [.35, .25, .05]], c=[10, 10, 10], g=[.4, .4, .4],
                   m=[.0014, .0011, .0011], amp=[.6, .6, .6], peak=[14, 13, 11],
                   level=dict(common=dict(form="logou", sd=s2c, tau=1.4 * 1200.0 * kappa(s2c)),
                              idio=dict(form="logou", sd=s2d, tau=1.4 * 1200.0 * kappa(s2d))),
                   audit=dict(w=.25, rt=2.0, form="unif", lo=2.0, hi=30.0)),
}
if __name__ == "__main__":
    truth = {}
    for name, sp in EDGE.items():
        tr = gen.write(sp, sp["seed"] + 1000 * K, out / f"{name}_k{K}")
        truth[f"k{K}_{name}"] = {"cascade_matrix": tr["A"], "spectral_radius": tr["rho"],
                                 "caused_fraction": tr["fraction"]}
        print(name, json.dumps(tr))
    (out / f"edge_truth_k{K}.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")

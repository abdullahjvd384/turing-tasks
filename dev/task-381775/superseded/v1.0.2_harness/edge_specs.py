"""Class-edge attack (Identifiability): two specifications at the edges of the stated class, generated with the shipped
generator's code. usage: python edge_specs.py GENERATOR.py OUT_DIR [K]   (realisation K: seed + 1000 K)

edge_1  sharp kernels (every c_j = 1 s, gamma_j = 0.9), P(D <= 2) = 0.25 exactly (the stated floor), the delayed
        part of D piled up at the stated maximum (uniform on [250, 300] s), level at the spread bound
        (sd = 0.9 x mean) and at the correlation bound (Markov jumps with mean spacing 1200 s)
edge_2  slow kernels (every c_j = 10 s, gamma_j = 0.4, the heaviest tail), P(D <= 2) = 0.25, the delayed part of D
        on [2, 30] s (overlapping the kernel core, where the direction of a pair is hardest to read), log-OU level
        at the correlation bound (tau = 1200 kappa(sigma)) with sd = 0.9 x mean
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

spec_ = importlib.util.spec_from_file_location("gen", sys.argv[1])
gen = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(gen)
out = Path(sys.argv[2]); K = int(sys.argv[3]) if len(sys.argv) > 3 else 0
sig = float(np.sqrt(np.log(1.0 + 0.9 ** 2)))                      # log-sd with sd = 0.9 x mean
kappa = sig * sig * np.exp(sig * sig) / (np.exp(sig * sig) - 1.0)
EDGE = {
    "edge_1": dict(seed=4901, A=[[.15, .05, .45], [.05, .10, .25], [.30, .20, .05]], c=[1, 1, 1], g=[.9, .9, .9],
                   m=[.0015, .0010, .0012], amp=[.6, .6, .6], peak=[14, 13, 11],
                   level=dict(form="jump", sd=sig, tau=1200.0),
                   audit=dict(w=.25, rt=2.0, form="unif", lo=250.0, hi=300.0)),
    "edge_2": dict(seed=4902, A=[[.10, .10, .30], [.05, .10, .30], [.35, .25, .05]], c=[10, 10, 10], g=[.4, .4, .4],
                   m=[.0014, .0011, .0011], amp=[.6, .6, .6], peak=[14, 13, 11],
                   level=dict(form="logou", sd=sig, tau=1200.0 * kappa),
                   audit=dict(w=.25, rt=2.0, form="unif", lo=2.0, hi=30.0)),
}
truth = {}
for name, sp in EDGE.items():
    tr = gen.write(sp, sp["seed"] + 1000 * K, out / f"{name}_k{K}")
    truth[f"k{K}_{name}"] = {"cascade_matrix": tr["A"], "spectral_radius": tr["rho"], "caused_fraction": tr["fraction"]}
    print(name, json.dumps(tr))
(out / f"edge_truth_k{K}.json").write_text(json.dumps(truth, indent=1), encoding="utf-8")

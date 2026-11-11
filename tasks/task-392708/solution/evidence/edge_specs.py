"""Class-edge datasets of #392708 for the Identifiability paragraph: specifications at the edges of the stated
class, written as development-style folders with their truth (tests/generate_data.py's simulator).

  edge_a  every c_j = 2 s, gamma at both bounds (0.4 / 0.9 / 0.4), alpha = 0.25 (the lower bound), the least
          bursty law (1 + Poisson(0.3) later trades in 30 % of decisions), later trades piled at the end of the
          window (beta(4, 1)), a jump level at the spread bound (SD = 0.9 x mean) with mean regime length 1200 s
          (the correlation bound itself), the daily shape at the 1.8 within-hour bound
  edge_b  c_j = 20 s, gamma = 0.9, alpha = 0.75 (the upper bound), heavy bursts (geometric, mean 3.2, variance 7)
          in 60 % of decisions, values with the widest spread (log-normal log-sd 1.6), a log-OU level at the
          spread bound with the correlation time at the bound's edge

usage: python edge_specs.py OUT_ROOT [--seed-offset K]
"""
import copy
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
spec = importlib.util.spec_from_file_location("gen", TASK / "tests" / "generate_data.py")
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)

SD_AT_09 = float(np.sqrt(np.log(1.0 + 0.9 ** 2)))          # log-sd whose level has SD = 0.9 x mean
EDGE = {
    "edge_a": dict(seed=7901, B=[[.30, .06, .00], [.06, .26, .05], [.00, .09, .28]], alpha=.25, c=[2, 2, 2],
                   g=[.4, .9, .4], m=[.0011, .0010, .0011], shape=[[(.9, 15, 24)], [(.9, 15, 24)], [(.9, 15, 24)]],
                   level=("jump", SD_AT_09, 1200), value=("lognormal", [.5, .5, .5], 1.2),
                   burst=dict(p=.3, law="poisson", nu=.3, mix=G.sym_mix(.8), delay="beta", a=4.0, b=1.0)),
    "edge_b": dict(seed=7902, B=[[.20, .05, .00], [.05, .18, .05], [.00, .06, .20]], alpha=.75, c=[20, 20, 20],
                   g=[.9, .9, .9], m=[.0009, .0009, .0009], shape=[[(.4, 15, 24)], [(.4, 15, 24)], [(.4, 15, 24)]],
                   level=("logou", SD_AT_09, 4000), value=("lognormal", [.4, .4, .4], 1.6),
                   burst=dict(p=.6, law="geom", nmean=3.2, mix=G.sym_mix(.8), delay="unif")),
}


def main(root, offset=0):
    root = Path(root)
    for name, sp in EDGE.items():
        G.SPECS[name] = sp
        rec = G.run_one(name, root / f"{name}_k{offset}", offset)
        print(name, rec["n_trades"], np.round(rec["endogenous_fraction"], 3).tolist())


if __name__ == "__main__":
    off = int(sys.argv[sys.argv.index("--seed-offset") + 1]) if "--seed-offset" in sys.argv else 0
    main(sys.argv[1], off)

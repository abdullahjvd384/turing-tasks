"""Class-edge stress datasets (identifiability attack at the edge of the stated class; dev only, never shipped).
Every column sum of A at the stated lower bound 0.3, every kernel scale at c = 2 s, gamma at both bounds, and
the salience law at the edges of the stated class (variance 0.8 to 3, support [0, 8]):
edge_1: two-point salience {0, 1.8} (variance 0.8, the lower bound), gamma 0.7 / 1.5 / 0.7, the least bursty
        co-evoked law (1 + Poisson(0.3), p = 0.6, uniform delays), Markov-jump level at the stated correlation
        bound (tau = 1200 s) and spread bound (CV 0.90, log-sd 0.77).
edge_2: a rare large salience: nu = 8 with probability 0.02, otherwise 6/7 (variance 1.0), gamma 1.5 / 0.7 / 1.1,
        co-evoked delays piled up at the end of the window (beta(4, 1)), large clusters (geometric, mean 3), log-OU
        level with tau = 1200 kappa(0.77) (slope at the bound).
edge_3: two-point salience {0, 4} (variance 3.0, the upper bound), gamma 0.7 everywhere, scales 2 / 20 / 2 s.
usage: python edge_specs.py <out_root>
"""
import copy
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks" / "task-393474" / "tests"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))   # shipped copy (solution/evidence/)
import generate_data as G  # noqa: E402

_var, _max, _draw = G.salience_variance, G.salience_max, G.salience_draw


def var(s):
    if s["form"] == "atom":
        a = (1.0 - 8.0 * s["p"]) / (1.0 - s["p"])
        return (1.0 - s["p"]) * a * a + s["p"] * 64.0 - 1.0
    return _var(s)


def mx(s):
    return 8.0 if s["form"] == "atom" else _max(s)


def draw(rng, s, n):
    if s["form"] == "atom":
        a = (1.0 - 8.0 * s["p"]) / (1.0 - s["p"])
        return np.where(rng.uniform(0.0, 1.0, n) < s["p"], 8.0, a)
    return _draw(rng, s, n)


G.salience_variance, G.salience_max, G.salience_draw = var, mx, draw
sd = 0.77
kappa = sd * sd * np.exp(sd * sd) / (np.exp(sd * sd) - 1)
G.SPECS["edge/edge_1"] = dict(seed=9201, A=[[.20, .05, .05], [.05, .20, .05], [.05, .05, .20]], c=[2, 2, 2], g=[.7, 1.5, .7],
                              m=[.0034, .0033, .0034], amp=[.9, .9, .9], peak=[15, 15, 15],
                              level=dict(form="jump", sd=sd, tau=1200),
                              cm=dict(p=.6, law="poisson", nu=.3, mix=G._mix(.6), delay="unif"),
                              sal=dict(form="two", p=1 / 1.8))
G.SPECS["edge/edge_2"] = dict(seed=9202, A=[[.25, .05, .00], [.05, .20, .05], [.00, .05, .25]], c=[2, 2, 2], g=[1.5, .7, 1.1],
                              m=[.0030, .0030, .0030], amp=[.6, .6, .6], peak=[14, 16, 18],
                              level=dict(form="logou", sd=sd, tau=float(np.ceil(1200 * kappa))),
                              cm=dict(p=.3, law="geom", nmean=3.0, mix=G._mix(.7), delay="beta", a=4.0, b=1.0),
                              sal=dict(form="atom", p=.02))
G.SPECS["edge/edge_3"] = dict(seed=9203, A=[[.20, .05, .10], [.05, .20, .10], [.05, .05, .10]], c=[2, 20, 2], g=[.7, .7, .7],
                              m=[.0032, .0032, .0032], amp=[.7, .7, .7], peak=[15, 15, 15],
                              level=dict(form="semimarkov", sd=.7, tau=1500),
                              cm=dict(p=.35, law="fixed", nmax=4, mix=G._mix(.8), delay="exp", scale=.5),
                              sal=dict(form="two", p=.25))

root = Path(sys.argv[1])
base = G.SPECS["edge/edge_1"]
def var(**kw):
    s = copy.deepcopy(base); s.update(kw); return s
A = np.asarray(base["A"])
G.SPECS["diag/c25"] = var(seed=9231, c=[2.5, 2.5, 2.5])
G.SPECS["diag/c3"] = var(seed=9232, c=[3, 3, 3])
for name in ("diag/c25", "diag/c3"):
    rec = G.run_one(name, root / name.split("/")[1], 0)
    print(name, rec["n_calls"], round(rec["salience_variance"], 3), np.round(np.asarray(G.SPECS[name]["A"]).sum(0), 3).tolist())

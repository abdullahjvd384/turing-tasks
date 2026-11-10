"""Prototype specifications for the kill-fast round (seeds 900+; never shipped)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks" / "task-404488" / "tests"))
import generate_data as G  # noqa: E402

mix = G._mix
B = lambda a, b: ("beta", a, b)
ONE = ("one",)

# salience-pair laws
LAWS = {
    # song / alarm / quiet kinds: strongly negative correlation
    "kinds_neg": dict(comp=[(0.38, "ind", 1.0, B(2.0, 2.0), 0.0, ONE),
                            (0.38, "ind", 0.0, ONE, 1.0, B(2.0, 2.0)),
                            (0.24, "ind", 0.0, ONE, 0.0, ONE)]),
    # mixed kinds with a heterospecific component in songs: moderately negative
    "kinds_mid": dict(comp=[(0.35, "ind", 1.0, B(1.5, 3.0), 0.25, ONE),
                            (0.30, "ind", 0.15, ONE, 1.0, B(1.0, 2.0)),
                            (0.35, "com", 0.2, B(2.0, 6.0), 0.2, B(2.0, 6.0))]),
    # independent pair: zero correlation
    "indep": dict(comp=[(1.0, "ind", 1.0, B(0.5, 3.5), 1.0, B(0.4, 1.6))]),
    # loudness: one shared factor plus independent noise: positive correlation
    "loud": dict(comp=[(0.7, "com", 1.0, B(0.6, 3.0), 1.0, B(0.6, 3.0)),
                       (0.3, "ind", 0.6, B(1.0, 3.0), 0.6, B(1.0, 3.0))]),
    # scalar salience (corr 1): what #393474 assumes
    "scalar": dict(comp=[(1.0, "com", 1.0, B(0.4, 2.4), 1.0, B(0.4, 2.4))]),
}

BASE = dict(c=[4, 8, 5], g=[1.0, 1.15, 0.95], base=[.0021, .0020, .0022], amp=[.7, .6, .8], peak=[15, 16, 14],
            level=dict(form="jump", sd=.6, tau=2400),
            cm=dict(p=.30, law="poisson", nu=1.2, mix=mix(.8), delay="exp", scale=.6))

A1 = [[.28, .10, .08], [.10, .25, .12], [.12, .12, .30]]   # diag .25-.30, heterospecific column sums .20-.22

SPECS = {}
for k, (name, law) in enumerate(LAWS.items()):
    SPECS[f"p_{name}"] = dict(BASE, seed=900 + k, A=A1, sal=law)
SPECS["p_kinds_neg_logou"] = dict(BASE, seed=910, A=A1, sal=LAWS["kinds_neg"],
                                  level=dict(form="logou", sd=.6, tau=2400))

if __name__ == "__main__":
    for n, s in SPECS.items():
        m = G.salience_moments(s["sal"])
        print(n, {k: round(v, 3) for k, v in m.items()})

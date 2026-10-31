"""Class-edge specifications for split-order-reflexivity (identifiability attack on the stated class).

edge_a  plans hardest to tell from same-instrument evocation: gaps piled at the lower end of [30, 300] s (log-normal,
        median 40 s, log-sd 0.6), heavy-tailed slow kernels at the edge of the stated ranges (c = 20 s, gamma = 0.4:
        about half of the evocation mass lies between 30 and 300 s), strong self-evocation and NO cross-instrument
        evocation (the kernel shape is pinned only by the diagonal), geometric plans of mean 2, the least bursty
        decisions (1 + Poisson(0.3) in 20 % of decisions), the level at the correlation and spread bounds
edge_b  the longest plans the class allows (geometric with mean 3, capped at 12), gaps spread uniformly over the
        whole interval [30, 300] s, fast kernels (c = 2 s, gamma = 0.9), weak evocation, bursty decisions
        (geometric burst sizes of mean 3.2 in 35 % of decisions), a log-OU level at the spread bound
usage: python edge_specs.py OUT_DIR   (two realisations of each, seeds 9101/10101 and 9102/10102)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks" / "task-394683" / "tests"))
import generate_data as G  # noqa: E402

EDGE = {
    "edge_a": dict(seed=9101, B=[[.20, .00, .00], [.00, .18, .00], [.00, .00, .20]], c=[20, 20, 20], g=[.4, .4, .4],
                   m=[.0007, .0007, .0007], amp=[.6, .6, .6], peak=[15, 15, 15],
                   level=dict(form="jump", sd=.75, tau=1250),
                   burst=dict(p=.20, law="poisson", nu=.3, mix=G._mix(.8), delay="beta", a=4.0, b=1.0),
                   plan=dict(law="geom", q=.5, gap="lognorm", gmed=40., gsd=.6)),
    "edge_b": dict(seed=9102, B=[[.06, .02, .02], [.02, .06, .02], [.02, .02, .06]], c=[2, 2, 2], g=[.9, .9, .9],
                   m=[.0003, .0003, .0003], amp=[.8, .8, .8], peak=[16, 16, 16],
                   level=dict(form="logou", sd=.75, tau=3000),
                   burst=dict(p=.35, law="geom", nmean=3.2, mix=G._mix(.6), delay="unif"),
                   plan=dict(law="geom", q=2. / 3., gap="unif", glo=30., ghi=300.)),
}

if __name__ == "__main__":
    out = Path(sys.argv[1])
    for name, spec in EDGE.items():
        for k in (0, 1):
            times, inst, cause, role, _ = G.simulate(spec, np.random.default_rng(spec["seed"] + 1000 * k))
            d = out / f"{name}_k{k}"
            G.write_dataset(d, times, inst)
            rec = G.truth_record(spec, times, inst, cause, role)
            (d / "truth.json").write_text(json.dumps(rec, indent=1))
            print(name, k, rec["n_trades"], round(rec["spectral_radius"], 3), np.round(rec["endogenous_fraction"], 3),
                  np.round(rec["continuation_share"], 3), round(rec["plan_mean"], 3))

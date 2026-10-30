"""Class-edge stress datasets for the Identifiability paragraph of the README (reference fits in
edge_stress.txt). Two specifications at the edges of the stated class, two realisations each:
  edge_1  silence as deep and long as the stated deficit bound allows (psi = 0.02 for 230 s, then 1: deficit 225 s
          of the 240 s allowed), disturbance probability 0.35 (the stated maximum), the least bursty alarm law
          (1 + Poisson(0.3)), every c_j = 2 s, gamma at both bounds, a Markov-jump level at the correlation bound
          (tau = 1200 s) with standard deviation 0.88 times its mean
  edge_2  the slowest recovery (psi linear from 0.3 at 0 to 1 at 600 s: deficit 210 s), disturbance probability 0.35,
          alarm calls piled at the end of the 2-s window (beta(4, 1) delays), every c_j = 2 s, a log-OU level
          (log-sd 0.7, correlation time 1600 s)
usage: python edge_specs.py OUT_DIR   (writes OUT_DIR/edge_{1,2}_k{0,1}/ with calls.csv, record.csv, truth.json)
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
import generate_data as G  # noqa: E402

A = [[.30, .10, .00], [.10, .25, .05], [.00, .15, .30]]
EDGE = {
    "edge_1": dict(seed=9101, A=A, c=[2, 2, 2], g=[.4, .9, .65], m=[.0028, .0026, .0027], amp=[.8, .6, .9],
                   peak=[15, 16, 14], level=dict(form="jump", sd=.757, tau=1200),
                   cm=dict(p=.35, law="poisson", nu=.3, mix=G._mix(.7), delay="exp", scale=.6),
                   sil=dict(form="ramp", psi0=.02, d1=230.0, d2=230.001)),
    "edge_2": dict(seed=9102, A=A, c=[2, 2, 2], g=[.9, .4, .6], m=[.0027, .0026, .0026], amp=[.5, .7, .4],
                   peak=[16, 15, 17], level=dict(form="logou", sd=.7, tau=1600),
                   cm=dict(p=.35, law="geom", nmean=2.0, mix=G._mix(.7), delay="beta", a=4.0, b=1.0),
                   sil=dict(form="ramp", psi0=.3, d1=0.0, d2=600.0)),
}

if __name__ == "__main__":
    out = Path(sys.argv[1])
    for name, spec in EDGE.items():
        for k in (0, 1):
            t, s, cause, dist = G.simulate(spec, np.random.default_rng(spec["seed"] + 1000 * k))
            d = out / f"{name}_k{k}"
            G.write_dataset(d, t, s)
            rec = G.truth_record(spec, t, s, cause, dist)
            (d / "truth.json").write_text(json.dumps(rec, indent=1))
            print(name, k, rec["n_calls"], rec["n_disturbances"], round(rec["spectral_radius"], 3),
                  np.round(rec["response_fraction"], 3))

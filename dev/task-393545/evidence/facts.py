"""Facts of every generated dataset that the instruction's statements rely on (task 393545).

Checks, per dataset, from the generator specs and the written files: animals, records, track lengths,
bout-length support (largest bout with probability > 1e-12), loss probabilities (<= 0.4), animal factors (in [0.5, 2]), encamped/travelling
step-median ratio (<= 1/4, computed by Monte Carlo from the step laws).
usage: python facts.py > ../../../tasks/task-393545/solution/evidence/facts.txt
"""
import sys
from pathlib import Path

import numpy as np

TASK = Path(__file__).resolve().parents[3] / "tasks" / "task-393545"
sys.path.insert(0, str(TASK / "tests"))
import generate_data as G  # noqa: E402


def records(name):
    if name.startswith("dataset_"):
        return TASK / "environment" / "data" / name / "records.csv"
    return TASK / "tests" / "data" / name / "hidden_records.csv"


rng = np.random.default_rng(1)
print("dataset   animals records  track h   max d(E) max d(T)  mu_E    lam_E   mu_T   lam_T   "
      "loss E/T    factors      median ratio E/T")
for name, spec in G.SPECS.items():
    import pandas as pd
    df = pd.read_csv(records(name))
    lens = df.groupby("animal").size()
    pE, pT = G.state_pmf(spec, "encamped"), G.state_pmf(spec, "travelling")
    muE, lamE = G.dwell_truth(pE)
    muT, lamT = G.dwell_truth(pT)
    maxE = int(G.D[np.flatnonzero(pE > 1e-12).max()])
    maxT = int(G.D[np.flatnonzero(pT > 1e-12).max()])
    xs = {s: np.median(G.draw_step(spec["step"][s], 400000, rng)) for s in G.STATES}
    fk = spec["factors"]
    frange = {"none": "1", "lognorm": "[0.5, 2]", "unif": f"[{fk[1]}, {fk[2]}]" if len(fk) > 2 else "",
              "two": f"{{{fk[1]}, {fk[2]}}}" if len(fk) > 2 else ""}[fk[0]]
    print(f"{name:9s} {lens.size:5d} {len(df):8d}  {lens.min():3d}-{lens.max():3d}   {maxE:6d}  {maxT:6d}   "
          f"{muE:6.2f} {lamE:7.2f} {muT:6.2f} {lamT:7.2f}   {spec['miss']['encamped']:.2f}/{spec['miss']['travelling']:.2f}"
          f"   {fk[0]:8s}{frange:10s}  {xs['encamped'] / xs['travelling']:.3f}")
print()
print("Stated restrictions: encamped bouts 2..120 h, travelling bouts 2..40 h; loss probability <= 0.4; animal factor")
print("in [0.5, 2]; encamped step median <= 1/4 of the travelling one; 200 animals, tracks 60..200 h; additional")
print("datasets 25,000-27,000 records, at most 1.01 x the largest development dataset (26,569).")

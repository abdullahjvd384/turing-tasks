"""Facts of every generated dataset that the instruction's statements rely on (task 393545, v4).

Per dataset, from the generator specs and the written files: animals, records, track lengths; the drawn tempo
factors (range, inside [0.5, 2]); the length-bias factor E[theta] E[1/theta] of the drawn factors (a pooled bout law
estimates the bout-weighted mixture, whose mean is about 1 / that factor times the animal-averaged mean); the expected
number of bouts per animal (track length / mean cycle length); the largest bout lengths with positive probability
(<= 120 encamped, <= 40 travelling); loss probabilities (<= 0.4); animal step factors (in [0.5, 2]); the
encamped/travelling step-median ratio (<= 1/4, Monte Carlo from the step laws); and the true values.
usage: python facts.py > ../../../tasks/task-393545/solution/evidence/facts.txt
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

TASK = Path(__file__).resolve().parents[3] / "tasks" / "task-393545"
sys.path.insert(0, str(TASK / "tests"))
import generate_data as G  # noqa: E402


def records(name):
    if name.startswith("dataset_"):
        return TASK / "environment" / "data" / name / "records.csv"
    return TASK / "tests" / "data" / name / "hidden_records.csv"


rng_mc = np.random.default_rng(1)
print("dataset   records  track h  theta range   E[th]E[1/th]  bouts/animal  max d E/T  loss E/T    step factors"
      "  median ratio  mean_E   mean_T   sd_E")
for name, spec in G.SPECS.items():
    df = pd.read_csv(records(name))
    lens = df.groupby("animal").size().to_numpy()
    rng = np.random.default_rng(spec["seed"])
    th = G.draw_tempo(spec["tempo"], G.N_ANIMALS, rng)
    muE = np.array([G.dwell_truth(G.animal_pmf(spec, "encamped", t))[0] for t in th])
    muT = np.array([G.dwell_truth(G.animal_pmf(spec, "travelling", t))[0] for t in th])
    bouts = lens / (muE + muT) * 2
    maxE = max(int(G.D[np.flatnonzero(G.animal_pmf(spec, "encamped", t) > 1e-12).max()]) for t in (th.min(), th.max()))
    maxT = max(int(G.D[np.flatnonzero(G.animal_pmf(spec, "travelling", t) > 1e-12).max()]) for t in (th.min(), th.max()))
    xs = {s: np.median(G.draw_step(spec["step"][s], 400000, rng_mc)) for s in G.STATES}
    fk = spec["factors"]
    print(f"{name:9s} {len(df):7d}  {lens.min():3d}-{lens.max():3d}  [{th.min():.3f}, {th.max():.3f}]   {th.mean() * (1 / th).mean():.3f}"
          f"        {bouts.min():4.1f}-{bouts.max():4.1f}   {maxE:4d}/{maxT:<3d}  {spec['miss']['encamped']:.2f}/{spec['miss']['travelling']:.2f}"
          f"   {fk[0]:8s}    {xs['encamped'] / xs['travelling']:.3f}      {muE.mean():7.3f}  {muT.mean():7.3f}  {muE.std():6.3f}")
print()
print("Stated restrictions: tempo factor in [0.5, 2]; base laws supported within [3, 60] (encamped) and [3, 20]")
print("(travelling), so bouts last 2..120 h and 2..40 h; loss probability <= 0.4; step factor in [0.5, 2]; encamped step")
print("median <= 1/4 of the travelling one; 200 animals, tracks 60..200 h; additional datasets 24,500-26,500 records,")
print("at most 1.01 x the largest development dataset.")

"""Role confusion of a dumped sampler state against the generator's latent truth."""
import sys

import numpy as np

state, data = sys.argv[1], sys.argv[2]
s = np.load(state)
z = np.load(f"{data}/latent.npz")
t_all = np.round(z["t"], 3)
o = np.lexsort((z["inst"], t_all))
kind = z["kind"][o]; leg = z["leg"][o]; inst = z["inst"][o]
truth = np.where(leg, 2, np.where(kind == 0, 0, 1))
est = s["role"]
names = ["exo", "evo", "leg"]
print("rows truth, cols sampled (exo, evo, leg)")
for a in range(3):
    print(names[a], [int(((truth == a) & (est == b)).sum()) for b in range(3)])
# endogenous status (decision kind) confusion by instrument
lead = s["lead"]
endo_est = np.where(est == 2, est[np.maximum(lead, 0)] == 1, est == 1)
endo_true = kind == 1
for j in range(3):
    sel = inst == j
    print("inst", j, "endo true", round(endo_true[sel].mean(), 4), "sampled", round(endo_est[sel].mean(), 4))

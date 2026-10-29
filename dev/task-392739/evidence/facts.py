"""Facts of every shipped dataset (task 392739, v2) behind the instruction's stated ranges: R, detection probabilities,
the hidden importation factor's stationary SD / mean (exact, from the generator's law) and realised mean and SD, its
time scale, counts, and the largest additional-to-development size ratio. Writes solution/evidence/facts.txt."""
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "tasks" / "task-392739"
sys.path.insert(0, str(TASK / "tests"))
import generate_data as G  # noqa: E402

lines = ["dataset   R      pi_symptom pi_trace eta law               law SD/mean realised mean/SD detected "
         "(of which imported)"]
sizes = {}
for name in G.DEV + G.HIDDEN:
    sp = G.SPECS[name]
    _, _, _, truth, info = G.make(name)
    sizes[name] = info["detected"]
    kind, tau, sd = sp["eta"]
    law = np.sqrt(np.exp(sd ** 2) - 1)                 # lognormal values (switching) or lognormal marginal (AR)
    lines.append(f"{name:9s} {truth['reproduction_number']:.4f} {sp['pi_symptom']:<10} {sp['pi_trace']:<8} "
                 f"{str(sp['eta']):22s} {law:.3f}       {info['eta_mean']:.3f}/{info['eta_sd']:.3f}     "
                 f"{info['detected']:<8d} ({info['detected_imported']})")
ratio = max(sizes[h] for h in G.HIDDEN) / max(sizes[d] for d in G.DEV)
lines.append(f"largest additional / largest development dataset (detected cases): {ratio:.3f}")
lines.append("stated: R in [0.4, 0.8]; pi_symptom in [0.2, 0.35]; pi_trace in [0.6, 0.85]; eta mean 1, SD <= 0.9 "
             "(law), independent of V and of the epidemic, form and time scale not given; 17,000-27,000 detected; "
             "at most as many as the largest development dataset")
out = TASK / "solution" / "evidence" / "facts.txt"
out.write_text("\n".join(lines) + "\n", newline="\n")
print("\n".join(lines))

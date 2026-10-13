"""Finite-difference check of compl.CModel.nll_grad (free mode, mixture) on a small simulated survey."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import proto_v7 as P  # noqa: E402
import compl  # noqa: E402

S = dict(P.GD.HIDDEN["hidden_1"], n=2500)
g = P.simulate(S, "ramp", 12345)
gal = pd.DataFrame({k: g[k] for k in ("cz", "mag", "mag_err", "logw", "logw_err")})
meta = P.GD.survey_meta(S)
mode = sys.argv[1] if len(sys.argv) > 1 else "free"
m = compl.CModel(gal, meta, mode=mode)
nz = m.J if mode == "free" else 2
rng = np.random.default_rng(1)
p = m.start(-19.7, -7.2)
k = 2 + m.ns + m.nk
p[k] = 0.9
p[k + 1:k + 1 + m.nf] = rng.normal(0, 0.8, m.nf)
p[-nz:] = rng.normal(0, 1.0, nz) if mode == "free" else [-0.3, np.log(0.12)]
f0, g0 = m.nll_grad(p)
idx = [0, 1, 2, k, k + 3, len(p) - nz, len(p) - 1] + ([len(p) - m.J + 5] if mode == "free" else [])
for i in idx:
    h = 1e-5
    pp = p.copy(); pp[i] += h; fp, _ = m.nll_grad(pp)
    pm = p.copy(); pm[i] -= h; fm, _ = m.nll_grad(pm)
    fd = (fp - fm) / (2 * h)
    print(i, round(g0[i], 5), round(fd, 5), f"rel {abs(g0[i] - fd) / max(1e-6, abs(fd)):.1e}")

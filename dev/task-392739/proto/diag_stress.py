import os, sys
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
EV = r"C:\Users\abdul\OneDrive\Desktop\Turing-tasks\tasks\task-392739\solution\evidence"
sys.path.insert(0, EV); sys.path.insert(0, os.path.dirname(EV)); sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(EV)), "tests"))
import generate_data as G
import estimate
import stress_check as SC

k = int(sys.argv[1])
seed, kinds = SC.CONFIGS[k]
g = np.random.default_rng(seed)
r = len(kinds)
A = G.mixing(r, g, False)
pars = []
for kd in kinds:
    p = G.draw_params(kd, g)
    if kd in ("zkmix", "skew0"):
        p["scale"], p["blur"] = 1.0, G.BLUR_MAX
    pars.append(p)
X, A2 = SC.make(seed, kinds)
assert np.allclose(A, A2)
info = {}
Ah = estimate.identify(X, info=info)
C = np.abs(Ah.T @ A)
best = C.max(0)
print("config", k, "ratios2", info["ratios2"])
for i, p in enumerate(pars):
    print(f"   {p['kind']:9s} sd={p['scale']:.2f} blur={p['blur']:.2f} {' '.join(f'{kk}={p[kk]:.2f}' for kk in ('q','nu','k','w') if kk in p)}  best angle {np.degrees(np.arccos(min(1, best[i]))):.2f}")
G_ = np.abs(A.T @ A); np.fill_diagonal(G_, 0)
print("   min line angle", np.degrees(np.arccos(G_.max())))

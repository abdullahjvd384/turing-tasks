import os, sys, time
import numpy as np
import gen2
import comparator
from harness import angles

RLO, RHI = int(os.environ.get('RLO', 6)), int(os.environ.get('RHI', 8))
for seed in range(int(sys.argv[1]), int(sys.argv[2])):
    g = np.random.default_rng(5000 + seed)
    r = int(g.integers(RLO, RHI + 1))
    X, A, kinds, pars = gen2.make(seed, d=5, r=r, T=int(sys.argv[3]))
    t0 = time.time()
    info = {}
    Ah = comparator.identify(X, info=info)
    ang, ci = angles(Ah, A)
    a0, _ = angles(info["A0"], A)
    print(f"seed {seed} r {r} rhat {Ah.shape[1]} comp max {ang.max():.2f} (algebraic init max {a0.max():.2f}) "
          f"time {time.time()-t0:.0f}s sv {info['sv']} floor {info['floor']}")
    print("   ", " ".join(f"{kinds[c]}:{a:.2f}" for a, c in zip(ang, ci)), flush=True)

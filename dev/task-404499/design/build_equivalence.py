"""Objective and gradient of the calibration build (old_builds/estimate_calibration_build.py), the intermediate build
(old_builds/estimate_factor_build.py) and the shipped reference at three parameter points on every hidden file."""
import importlib.util, os, sys
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.join(HERE, "..", "..", "..", "tasks", "task-404499")
def load(name, path):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
F = load("final", os.path.join(TASK, "solution", "estimate.py"))
B = [load("calib", os.path.join(HERE, "old_builds", "estimate_calibration_build.py")),
     load("factor", os.path.join(HERE, "old_builds", "estimate_factor_build.py"))]
pts = [F.pack(np.full((3, 3), 0.08) + np.eye(3) * 0.15, [3.0] * 3, [0.6] * 3, F.Problem.LEVEL_START),
       F.pack([[.4, .05, .02], [.35, .15, .02], [.02, .3, .12]], [1.2, 2, 1.5], [.6, .75, .55], [-3.0, -2.0, 7.5, -0.7, 5.8]),
       F.pack([[.1, .4, .02], [.02, .12, .4], [.4, .02, .08]], [1.5, 1, 2.5], [.55, .8, .6], [-2.5, -2.3, 7.8, -1.0, 5.2])]
worst = [0.0, 0.0]
for k in range(1, 7):
    counts, mask = F.read_bars(os.path.join(TASK, "tests", "data", f"hidden_{k}", "hidden_bars.csv"))
    Pf = F.Problem(counts, mask); Pb = [M.Problem(counts, mask) for M in B]
    for x in pts:
        ff, gf = Pf.nll_grad(x)
        for Pm in Pb:
            fb, gb = Pm.nll_grad(x)
            worst[0] = max(worst[0], abs(ff - fb) / abs(fb)); worst[1] = max(worst[1], np.max(np.abs(gf - gb) / (1 + np.abs(gb))))
    print(f"hidden_{k}: max relative objective difference {worst[0]:.1e}, max gradient difference {worst[1]:.1e}", flush=True)
print(f"ALL: objective {worst[0]:.1e} relative, gradient {worst[1]:.1e} (|dg| / (1 + |g|))")

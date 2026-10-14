"""Candidate hidden structures for the hardening after blind trial careful_v3 (PROJECT_LOG §11.3,
step 1: "test cheaply first"). Not part of the task. Used through trial_regrade.py with
EXTRA_SPECS=lever_specs, which merges these into generate_data.SPECS for the run only.

Each candidate targets one rigid assumption of the passing program (§11.2) or of the whole class
of plateau-and-transition estimators:
  floor30_ramp, floor25_ramp  smooth p whose lowest level is well above max/10 (floor prior; weak
                              identification of a smooth floor)
  spike_steps                 G with half its mass exactly at zero (G smooth on a grid)
  staircase                   three close thresholds with moderate jumps (features below LR 20)
  lefttail_3steps             a third level in the sparsely published left tail (first run's T1)
  bump                        p rises past significance and falls again for very large t
                              (non-monotone smooth p)
Seeds are assigned by trial_regrade.py (9,500,000 + 1000 * index + replicate).
"""
from generate_data import S_RANGE

SPECS = {
    "lever_floor30_ramp": dict(seed=0, K=11000, s_range=S_RANGE,
                               s_law=(0.30, [(0.70, 0.14, 0.20)]),
                               G=("normal", 0.12, 0.22),
                               p=("ramps", 0.30, [(0.70, 2.2, 1.0, +1)])),
    "lever_floor25_ramp": dict(seed=0, K=12000, s_range=S_RANGE,
                               s_law=(0.30, [(0.35, 0.13, 0.12), (0.35, 0.30, 0.15)]),
                               G=("normal", 0.25, 0.25),
                               p=("ramps", 0.25, [(0.75, 1.8, 0.6, +1)])),
    "lever_spike_steps": dict(seed=0, K=12000, s_range=S_RANGE,
                              s_law=(0.30, [(0.40, 0.13, 0.15), (0.30, 0.33, 0.20)]),
                              G=("mix", [(0.5, 0.0, 0.0), (0.5, 0.40, 0.25)]),
                              p=("steps", [0.0, 1.96], [0.15, 0.40, 1.0])),
    "lever_staircase": dict(seed=0, K=11000, s_range=S_RANGE,
                            s_law=(0.35, [(0.40, 0.14, 0.15), (0.25, 0.42, 0.12)]),
                            G=("normal", 0.20, 0.25),
                            p=("steps", [1.645, 1.96, 2.576], [0.15, 0.35, 0.60, 1.0])),
    "lever_lefttail_3steps": dict(seed=0, K=12000, s_range=S_RANGE,
                                  s_law=(0.30, [(0.40, 0.13, 0.15), (0.30, 0.33, 0.20)]),
                                  G=("gamma", 2.0, 0.20, 0.25, +1),
                                  p=("steps", [-1.96, 0.0, 1.96], [0.30, 0.15, 0.40, 1.0])),
    "lever_bump": dict(seed=0, K=11000, s_range=S_RANGE,
                       s_law=(0.30, [(0.70, 0.14, 0.20)]),
                       G=("normal", 0.20, 0.25),
                       p=("ramps", 0.15, [(0.85, 1.8, 0.5, +1), (-0.55, 3.5, 0.6, +1)])),
}

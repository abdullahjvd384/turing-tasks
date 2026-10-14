"""Second round of candidate structures (2026-10-14): features of p in the far right tail, where
only precise studies are published and a feature of p is confounded with the right tail of G.
careful_v3 missed a smooth fall at t = 3.5 by -0.080 (lever_specs.lever_bump, replicate 0) while
the reference was +0.005. This sweep varies the location and depth of the fall, tries a second
rise instead of a fall, and changes the shape of G. Used through EXTRA_SPECS=lever_specs2.
"""
from generate_data import S_RANGE

S_LAW = (0.30, [(0.70, 0.14, 0.20)])
RISE = (0.85, 1.8, 0.5, +1)
SPECS = {
    # fall location
    "bump_c30": dict(seed=0, K=11000, s_range=S_RANGE, s_law=S_LAW, G=("normal", 0.20, 0.25),
                     p=("ramps", 0.15, [RISE, (-0.55, 3.0, 0.6, +1)])),
    "bump_c40": dict(seed=0, K=11000, s_range=S_RANGE, s_law=S_LAW, G=("normal", 0.20, 0.25),
                     p=("ramps", 0.15, [RISE, (-0.55, 4.0, 0.6, +1)])),
    # deeper fall (to 0.25)
    "bump_c35_deep": dict(seed=0, K=11000, s_range=S_RANGE, s_law=S_LAW, G=("normal", 0.20, 0.25),
                          p=("ramps", 0.15, [RISE, (-0.75, 3.5, 0.6, +1)])),
    # other shapes of G under the original bump
    "bump_c35_sd35": dict(seed=0, K=11000, s_range=S_RANGE, s_law=S_LAW, G=("normal", 0.20, 0.35),
                          p=("ramps", 0.15, [RISE, (-0.55, 3.5, 0.6, +1)])),
    "bump_c35_gamma": dict(seed=0, K=11000, s_range=S_RANGE, s_law=S_LAW, G=("gamma", 2.5, 0.20, 0.28, +1),
                           p=("ramps", 0.15, [RISE, (-0.55, 3.5, 0.6, +1)])),
    # a second rise in the far tail instead of a fall ("only very strong results are always published")
    "rise2_ramp": dict(seed=0, K=11000, s_range=S_RANGE, s_law=S_LAW, G=("normal", 0.20, 0.25),
                       p=("ramps", 0.12, [(0.38, 1.96, 0.3, +1), (0.50, 3.5, 0.5, +1)])),
    "rise2_step": dict(seed=0, K=11000, s_range=S_RANGE, s_law=S_LAW, G=("normal", 0.20, 0.25),
                       p=("steps", [1.96, 3.5], [0.12, 0.50, 1.0])),
}

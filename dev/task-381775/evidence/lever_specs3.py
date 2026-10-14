"""Third round of candidates (2026-10-14): moderate-contrast smooth selection. careful_v3 found
no selection at all on one replicate of a ramp from 0.30 to 1 (lever_specs.lever_floor30_ramp,
+0.107): with a nonparametric G the ramp's likelihood gain fell below its threshold. This sweep
varies the floor (contrast), the ramp width and the shape of G. Used through
EXTRA_SPECS=lever_specs3.
"""
from generate_data import S_RANGE

S_LAW = (0.30, [(0.70, 0.14, 0.20)])
S_LAW2 = (0.35, [(0.40, 0.14, 0.15), (0.25, 0.42, 0.12)])
SPECS = {}
for floor in (0.25, 0.35, 0.45):
    for width in (0.7, 1.2):
        SPECS[f"ramp_f{int(floor*100)}_w{int(width*10)}"] = dict(
            seed=0, K=11000, s_range=S_RANGE, s_law=S_LAW, G=("normal", 0.15, 0.25),
            p=("ramps", floor, [(1.0 - floor, 2.0, width, +1)]))
# the same contrast with a skewed G and with a shouldered G
SPECS["ramp_f35_w10_gamma"] = dict(seed=0, K=11000, s_range=S_RANGE, s_law=S_LAW2,
                                   G=("gamma", 2.5, 0.22, 0.26, +1),
                                   p=("ramps", 0.35, [(0.65, 2.0, 1.0, +1)]))
SPECS["ramp_f35_w10_shoulder"] = dict(seed=0, K=11000, s_range=S_RANGE, s_law=S_LAW2,
                                      G=("mix", [(0.7, 0.10, 0.14), (0.3, 0.55, 0.18)]),
                                      p=("ramps", 0.35, [(0.65, 2.0, 1.0, +1)]))

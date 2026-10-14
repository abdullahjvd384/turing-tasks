"""Alternatives for hidden_4 and hidden_5 after the design-4 reference calibration (2026-10-14):
hidden_4 (ramp 0.35/1.2) gave the reference SD 0.016 and worst 0.038; hidden_5 (fall at 3.5)
one fit at +0.049. Candidates keep the bite (wide-ish moderate ramp; smooth far-tail fall) and
aim at a reference worst of about 0.03 or less over 20 replicates. Used through
EXTRA_SPECS=lever_specs5 with calibrate.py (reference) and trial_regrade.py (careful_v3).
"""
from generate_data import S_RANGE

L4 = (0.30, [(0.70, 0.15, 0.22)])
L5 = (0.35, [(0.65, 0.14, 0.20)])
SPECS = {
    "h4a_f35_w10": dict(seed=0, K=12000, s_range=S_RANGE, s_law=L4, G=("normal", 0.15, 0.25),
                        p=("ramps", 0.35, [(0.65, 2.1, 1.0, +1)])),
    "h4b_f40_w8": dict(seed=0, K=12000, s_range=S_RANGE, s_law=L4, G=("normal", 0.15, 0.25),
                       p=("ramps", 0.40, [(0.60, 2.0, 0.8, +1)])),
    "h4c_f35_w12_K14": dict(seed=0, K=12000, s_range=S_RANGE, s_law=(0.30, [(0.70, 0.13, 0.22)]), G=("normal", 0.15, 0.25),
                            p=("ramps", 0.35, [(0.65, 2.1, 1.2, +1)])),
    "h5a_c33": dict(seed=0, K=10500, s_range=S_RANGE, s_law=L5, G=("normal", 0.22, 0.25),
                    p=("ramps", 0.15, [(0.85, 1.8, 0.5, +1), (-0.55, 3.3, 0.6, +1)])),
    "h5b_d65": dict(seed=0, K=10500, s_range=S_RANGE, s_law=L5, G=("normal", 0.22, 0.25),
                    p=("ramps", 0.15, [(0.85, 1.8, 0.5, +1), (-0.65, 3.5, 0.6, +1)])),
    "h5c_sd22": dict(seed=0, K=10500, s_range=S_RANGE, s_law=L5, G=("normal", 0.22, 0.22),
                     p=("ramps", 0.15, [(0.85, 1.8, 0.5, +1), (-0.55, 3.5, 0.6, +1)])),
}

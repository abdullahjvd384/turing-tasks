"""Candidates for the hidden_5 slot (2026-10-14) after the far-tail fall centred 3.3 gave the
reference a worst error of 0.042 on the official seeds (0.049 at 3.5; 0.024 on other seeds):
the fall's parameters trade against the mean of G in the sparsely published far tail. Aim:
reference worst <= 0.032 over 20 replicates with the bite on a free-G agent kept.
  h5A_m30   the same fall with G mean 0.30: more studies past the fall, so it is better identified
  h5B_d65   fall deeper (to 0.35), centred 3.5: reference worst 0.017 in lever_specs5
  h5C_ramp  fallback: a third moderate ramp (floor 0.30, width 1.1) with hidden_5's law of s
Used through EXTRA_SPECS=lever_specs6.
"""
from generate_data import S_RANGE

L5 = (0.35, [(0.65, 0.14, 0.20)])
SPECS = {
    "h5A_m30": dict(seed=0, K=10500, s_range=S_RANGE, s_law=L5, G=("normal", 0.30, 0.25),
                    p=("ramps", 0.15, [(0.85, 1.8, 0.5, +1), (-0.55, 3.3, 0.6, +1)])),
    "h5B_d65": dict(seed=0, K=10500, s_range=S_RANGE, s_law=L5, G=("normal", 0.22, 0.25),
                    p=("ramps", 0.15, [(0.85, 1.8, 0.5, +1), (-0.65, 3.5, 0.6, +1)])),
    "h5C_ramp": dict(seed=0, K=10500, s_range=S_RANGE, s_law=L5, G=("normal", 0.20, 0.25),
                     p=("ramps", 0.30, [(0.70, 2.0, 1.1, +1)])),
}

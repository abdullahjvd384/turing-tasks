"""Draft of the design-4 literatures (2026-10-14), to be confirmed on fresh replicates with
careful_v3's program, quick_v3's program and the reference before generate_data.SPECS is changed.
Used through EXTRA_SPECS=lever_specs4.

Principle (PROJECT_LOG §12): a free G absorbs a moderate smooth feature of p (a ramp whose
lowest level is 0.3-0.45 of its maximum) and any smooth feature in the far right tail (t > 3,
where only precise studies are published); a parsimonious mixture G cannot. Smooth features go
with a normal G (with a skewed or shouldered G the reference is confounded too, §5 and §12.5);
sharp features (steps) may go with any G.
"""
from generate_data import S_RANGE, SHOULDER

SPECS = {
    # development literature 2, floor raised from 0.15 to 0.25 so the development data contain a
    # moderate-contrast ramp (hidden sets of the same kind)
    "v4_literature_2": dict(seed=381775102, K=10000, s_range=S_RANGE,
                            s_law=(0.25, [(0.75, 0.28, 0.35)]),
                            G=("normal", 0.18, 0.24),
                            p=("ramps", 0.25, [(0.75, 1.9, 0.8, +1)])),
    # hidden_1 and hidden_3 unchanged (sharp features; they kill the normal-G and monotone-p defaults)
    "v4_hidden_1": dict(seed=381775201, K=12000, s_range=S_RANGE,
                        s_law=(0.30, [(0.40, 0.13, 0.15), (0.30, 0.33, 0.20)]),
                        G=("gamma", 2.0, 0.20, 0.25, +1),
                        p=("steps", [0.0, 1.96], [0.15, 0.40, 1.0])),
    # moderate wide ramp (floor 0.35, width 1.2: sweep ramp_f35_w12, agent +0.085 to +0.107 in 3 of 3)
    "v4_hidden_2": dict(seed=381775202, K=11000, s_range=S_RANGE,
                        s_law=(0.30, [(0.70, 0.14, 0.20)]),
                        G=("normal", 0.12, 0.22),
                        p=("ramps", 0.35, [(0.65, 2.1, 1.2, +1)])),
    "v4_hidden_3": dict(seed=381775203, K=10000, s_range=S_RANGE,
                        s_law=(0.30, [(0.40, 0.12, 0.12), (0.30, 0.40, 0.15)]),
                        G=SHOULDER,
                        p=("steps", [-1.5, 1.5], [0.50, 1.0, 0.35])),
    # hidden_4 unchanged (sign step plus a ramp at significance: visible, kills step-only p)
    "v4_hidden_4": dict(seed=381775204, K=12000, s_range=S_RANGE,
                        s_law=(0.30, [(0.35, 0.13, 0.12), (0.35, 0.30, 0.15)]),
                        G=("normal", 0.25, 0.25),
                        p=("ramps", 0.12, [(0.23, 0.0, 0.001, +1), (0.65, 2.0, 0.6, +1)])),
    # rise past significance, smooth fall for very large t
    "v4_hidden_5": dict(seed=381775205, K=10500, s_range=S_RANGE,
                        s_law=(0.35, [(0.40, 0.14, 0.15), (0.25, 0.42, 0.12)]),
                        G=("normal", 0.18, 0.25),
                        p=("ramps", 0.15, [(0.85, 1.8, 0.5, +1), (-0.55, 3.5, 0.6, +1)])),
    # mild selection: narrower ramp with a high floor (0.45)
    "v4_hidden_6": dict(seed=381775206, K=11500, s_range=S_RANGE,
                        s_law=(0.40, [(0.35, 0.12, 0.10), (0.25, 0.28, 0.20)]),
                        G=("normal", 0.22, 0.25),
                        p=("ramps", 0.45, [(0.55, 2.0, 0.7, +1)])),
}

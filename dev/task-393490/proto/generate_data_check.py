import numpy as np
from family import G_of, KT
def barrier(spec):
    G = G_of(spec); x = np.linspace(0, 12, 24001); Fc = spec["fc"]*KT
    m = (x >= spec["qs"]) & (x <= spec["qe"])
    return max(float((G(x) - (Fc+o)/KT*x)[m].max() - (G(x) - (Fc+o)/KT*x).min()) for o in spec["obs"])

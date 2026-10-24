import math, numpy as np
from model import *
def scenario_A():
    F_REF = 14.0
    ctrl_x = np.array([-4, -2, 0, 2, 4.5, 6.5, 8, 9.5, 11, 13, 15, 17, 19, 21, 23.0])
    ctrl_u = np.array([9, 2.6, 0, 1.6, 3.4, 2.4, 1.9, 2.3, 3.2, 1.9, 0.8, 0.4, 1.0, 2.8, 6.0])
    G0 = landscape(ctrl_x, ctrl_u, F_REF, -4, 23)
    logD = logD_fn(10.0, [(math.log(0.35), 11.0, 2.0)])
    return dict(G0=G0, logD=logD, forces=[13.4, 13.7, 14.0, 14.3, 14.6], dt=0.05, nobs=60000, sigma=1.0,
                target=12.6, a=0.0, b=16.0)
def make(sc, seed):
    rng = np.random.default_rng(seed)
    ys, xs = [], []
    for f in sc["forces"]:
        y, x = simulate(sc["G0"], sc["logD"], f, sc["dt"], sc["nobs"], sc["sigma"], rng)
        ys.append(y); xs.append(x)
    return ys, xs


def scenario_B():
    """Two barriers; the inner one limits unfolding at the measured forces, the outer one at the target."""
    F_REF = 14.0
    ctrl_x = np.array([-4, -2, 0, 2, 4.0, 6.0, 7.5, 9.0, 11, 13, 15, 17, 19, 21, 23.0])
    ctrl_u = np.array([9, 2.6, 0, 1.7, 3.4, 2.0, 1.3, 1.5, 2.1, 1.3, 0.6, 0.4, 1.0, 2.8, 6.0])
    G0 = landscape(ctrl_x, ctrl_u, F_REF, -4, 23)
    logD = logD_fn(10.0, [(math.log(0.35), 11.0, 2.0)])
    return dict(G0=G0, logD=logD, forces=[13.4, 13.7, 14.0, 14.3, 14.6], dt=0.05, nobs=60000, sigma=1.0,
                target=12.6, a=0.0, b=16.0)

"""v2 landscapes: common profile G0 (control points at f_ref), two path profiles inside (xl, xr), each a clamped
cubic spline through its own control points, joining G0 with matching value and slope at xl and xr."""
import math, sys
import numpy as np
from scipy.interpolate import CubicSpline
sys.path.insert(0, "../../../tasks/task-393490/tests")
from generate_data import landscape, log_d, KT


def path_profile(G0, xl, xr, px, pu, f_ref):
    """Path potential at f_ref through interior control points (px, pu); returns G_m(x) at zero force
    (equal to G0 outside (xl, xr))."""
    eps = 1e-4
    d0 = lambda x: (G0(x + eps) - G0(x - eps)) / (2 * eps) - f_ref / KT
    xs = np.concatenate([[xl], px, [xr]])
    us = np.concatenate([[G0(xl) - f_ref * xl / KT], pu, [G0(xr) - f_ref * xr / KT]])
    cs = CubicSpline(xs, us, bc_type=((1, float(d0(xl))), (1, float(d0(xr)))))

    def G(x):
        x = np.asarray(x, float)
        inside = (x > xl) & (x < xr)
        return np.where(inside, cs(np.clip(x, xl, xr)) + f_ref * x / KT, G0(x))
    return G


def build(p):
    G0 = landscape(p["cx"], p["cu"], p["f_ref"])
    G1 = path_profile(G0, p["xl"], p["xr"], p["p1x"], p["p1u"], p["f_ref"])
    G2 = path_profile(G0, p["xl"], p["xr"], p["p2x"], p["p2u"], p["f_ref"])
    return G0, G1, G2, log_d(*p["D"])


A = dict(cx=[-4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24],
         cu=[8, 2.2, 0, 1.5, 2.0, 2.0, 2.0, 2.0, 1.8, 1.2, 0.5, 0.3, 0.8, 2.4, 5.6], f_ref=14.0,
         xl=1.0, xr=15.5,
         p1x=[2.5, 3.6, 5.0, 7.0, 9.5, 12.0, 14.0], p1u=[2.4, 3.9, 3.2, 2.0, 1.2, 1.0, 0.9],
         p2x=[2.5, 4.0, 6.5, 9.0, 11.0, 12.8, 14.3], p2u=[1.2, 1.4, 1.6, 2.9, 3.9, 2.8, 1.2],
         D=(9.0, []), forces=[13.4, 13.7, 14.0, 14.3, 14.6], dt=0.05, target=12.6, a=0.0, b=18.0)

# B: strongly distinct paths: path 1 crosses an inner transition state (3.5 nm) into a low intermediate region;
# path 2 stays low from the folded well up to an outer transition state (11 nm)
B = dict(cx=[-4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24],
         cu=[8, 2.2, 0, 1.5, 2.0, 2.0, 2.0, 2.0, 1.8, 1.2, 0.5, 0.3, 0.8, 2.4, 5.6], f_ref=14.0,
         xl=1.0, xr=15.5,
         p1x=[2.4, 3.6, 5.0, 7.0, 9.5, 12.0, 14.0], p1u=[2.6, 4.2, 2.6, 1.1, 1.2, 1.4, 1.1],
         p2x=[2.5, 4.5, 6.8, 9.2, 11.0, 12.8, 14.3], p2u=[1.4, 1.5, 1.2, 2.6, 4.2, 2.6, 1.2],
         D=(9.0, []), forces=[13.4, 13.7, 14.0, 14.3, 14.6], dt=0.05, target=12.6, a=0.0, b=18.0)

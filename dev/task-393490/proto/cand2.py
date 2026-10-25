import numpy as np
def Dt(lo, hi, c=6.0, w=0.9):
    return dict(D0=float(np.sqrt(lo*hi)), a1=float(np.log(hi/lo)/2), c1=c, w1=w)
O = [-0.6, 0.0, 0.6]
SPECS = {
 "cand_A": dict(wells=[(2.5,3.0,0.0),(6.0,2.5,1.0),(9.5,2.0,0.0)], fc=2.0, D=Dt(0.3,3.0,6.0,0.8), s=0.35, frame_ms=2.0, obs=O, qry=[-2.5,2.5], qs=2.5, qe=9.5, seed=5000),
 "cand_B": dict(wells=[(2.3,3.2,0.0),(5.8,2.4,0.9),(9.6,2.0,0.2)], fc=2.1, D=Dt(3.0,0.3,5.9,0.8), s=0.40, frame_ms=2.0, obs=O, qry=[-2.4,2.5], qs=2.3, qe=9.6, seed=7000),
}

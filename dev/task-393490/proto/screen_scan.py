import numpy as np
from screen import screen
base = dict(wells=[(2.5,3.0,0.0),(6.0,2.5,1.0),(9.5,2.0,0.0)], fc=2.0, obs=[-0.6,0,0.6], qs=2.5, qe=9.5)
def D(lo, hi, c=6.0, w=1.0): return dict(D0=np.sqrt(lo*hi), a1=np.log(hi/lo)/2, c1=c, w1=w)
cases = {
 "C qry2 D4": dict(base, D=D(0.25,1.0,6,1.4), qry=[-2,2]),
 "C qry2.5 D4": dict(base, D=D(0.25,1.0,6,1.4), qry=[-2.5,2.5]),
 "C qry2.5 D8 w0.8": dict(base, D=D(0.15,1.2,6,0.8), qry=[-2.5,2.5]),
 "C qry3 D8 w0.8": dict(base, D=D(0.15,1.2,6,0.8), qry=[-3,3]),
 "C rev D8": dict(base, D=D(1.2,0.15,6,0.8), qry=[-2.5,2.5]),
 "C wide(2,6,10)": dict(base, wells=[(2.0,3.0,0.0),(6.0,2.0,1.2),(10.0,2.0,0.0)], qs=2.0, qe=10.0, D=D(0.15,1.2,6,0.8), qry=[-2.5,2.5]),
 "C deepI": dict(base, wells=[(2.5,3.0,0.0),(6.0,2.5,-0.5),(9.5,2.0,0.0)], D=D(0.15,1.2,6,0.8), qry=[-2.5,2.5]),
 "2well broad": dict(base, wells=[(3.0,2.5,0.0),(9.0,2.5,0.0)], bumps=[(6.0,-2.0,1.5)], qs=3.0, qe=9.0, D=D(0.15,1.2,6,0.8), qry=[-2.5,2.5]),
}
for k, s in cases.items():
    r = screen(s)
    print(f"{k:18s} obs {r['truth_obs']} q {r['truth_q']} bell {r['bell']} quad {r['quad']} constD {r['constD']} {r['bounds']}")

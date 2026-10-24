import numpy as np, math, sys, itertools
from model import *
import naive
def build(xi, ui, xo, uo, xu, uu, dip, F_REF=14.0):
    xm = 0.5*(xi+xo)
    cx = np.array([-4, -2, 0, 1.8, xi, xm, xo, xo+2.2, xu, xu+2, xu+4, xu+6.0])
    cu = np.array([9, 2.6, 0, 1.8, ui, ui-1.5, uo, uo-1.0, uu, uu+0.6, uu+2.4, uu+5.6])
    G0 = landscape(cx, cu, F_REF, -4, xu+6)
    logD = logD_fn(10.0, [(math.log(dip), xo, 2.0)])
    return G0, logD
forces = [13.4, 13.7, 14.0, 14.3, 14.6]
res = []
for xi, ui, xo, uo, dip, tgt in itertools.product([3.5], [3.2, 3.6], [11, 13], [0.6, 1.2, 1.8], [0.35, 1.0], [12.4, 12.8]):
    xu, uu = xo + 6, 0.3
    G0, logD = build(xi, ui, xo, uo, xu, uu, dip)
    T = np.array([mfpt(G0, logD, f, 0.0, xu - 2) for f in forces])
    Tt = mfpt(G0, logD, tgt, 0.0, xu - 2)
    errs = {}
    for name, fn in [("dhs23", lambda F,k,t: naive.dhs_extrap(F,k,t,2/3)), ("dhs12", lambda F,k,t: naive.dhs_extrap(F,k,t,1/2)),
                     ("quad", lambda F,k,t: math.exp(np.polyval(np.polyfit(F, np.log(k), 2), t)))]:
        e = (1/fn(forces, 1/T[:,0], tgt), 1/fn(forces, 1/T[:,1], tgt))
        errs[name] = [round(math.log(e[i]/Tt[i]),2) for i in range(2)]
    print(xi, ui, xo, uo, dip, tgt, "T meas", np.round(T[[0,-1]].ravel()/0.05).astype(int), "T*", np.round(np.array(Tt)/0.05).astype(int), errs, flush=True)

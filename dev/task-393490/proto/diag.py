import numpy as np, math
from scen import *
from model import generator
import ref
from scipy.interpolate import BSpline
sc = scenario_A()
G0, logD = sc["G0"], sc["logD"]
# (i) fine chain MFPT vs quadrature at f=14
f=14.0
edges=np.linspace(-12,40,1601); xc=0.5*(edges[1:]+edges[:-1]); h=edges[1]-edges[0]
U=G0(xc)-f*xc/KT; Q=generator(U, np.exp(logD(edges[1:-1])), h)
ia=np.argmin(abs(xc-0.0)); ib=np.argmin(abs(xc-16.0))
def chain_mfpt(Q, start, target):
    n=len(Q); keep=[i for i in range(n) if i!=target]
    T=np.linalg.solve(Q[np.ix_(keep,keep)], -np.ones(len(keep)))
    return T[keep.index(start)]
print("fine chain", chain_mfpt(Q, ia, ib), chain_mfpt(Q, ib, ia), "quad", mfpt(G0, logD, f, xc[ia], xc[ib]))
# (ii) representation: project truth onto the reference spline basis, MFPT
ys, xs = make(dict(sc, nobs=3000), 1)
m = ref.Model(ys, sc["forces"], sc["dt"])
Gt = G0(m.x); Gt -= Gt.min()
c = np.linalg.lstsq(m.BG, Gt, rcond=None)[0]
d = np.linalg.lstsq(m.BD, logD(m.edges[1:-1]), rcond=None)[0]
th = np.concatenate([c, d, [0.0]])
print("projected-truth MFPT at 14:", m.mfpt(th, 14.0, 0, 16), "truth", mfpt(G0, logD, 14.0, 0, 16))
print("projected-truth MFPT at target:", m.mfpt(th, 12.6, 0, 16), "truth", mfpt(G0, logD, 12.6, 0, 16))
print("max |G proj - G| on grid", np.abs(m.BG@c - Gt)[(m.x>-3)&(m.x<22)].max())
# coarse grid CTMC MFPT with projected functions
Uc = m.BG@c - 14*m.x/KT; Qc = generator(Uc, np.exp(m.BD@d), m.h)
ia=np.argmin(abs(m.x-0)); ib=np.argmin(abs(m.x-16))
print("coarse chain at 14", chain_mfpt(Qc, ia, ib), chain_mfpt(Qc, ib, ia), "cell centres", m.x[ia], m.x[ib])
pen = 2*((np.diff(c,2))**2).sum(); print("penalty at projected truth", pen)

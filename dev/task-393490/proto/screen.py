import os; os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import numpy as np
from scipy.optimize import minimize_scalar
from family import G_of, D_of, mfpt, check_bounds, KT

def screen(spec, n=24001):
    G, D = G_of(spec), D_of(spec)
    Fc = spec["fc"] * KT
    obs = [Fc + o for o in spec["obs"]]; qry = [Fc + o for o in spec["qry"]]
    qs, qe = spec["qs"], spec["qe"]
    T = lambda F, DD=D: np.log10(mfpt(G, DD, F, qs, qe, n))
    to = np.array([T(F) for F in obs]); tq = np.array([T(F) for F in qry])
    p = np.polyfit(obs, to, 1); bell = np.polyval(p, qry) - tq
    p2 = np.polyfit(obs, to, 2); quad = np.polyval(p2, qry) - tq
    def cD(lD): return np.array([T(F, lambda q: np.exp(lD)*np.ones_like(q)) for F in obs])
    r = minimize_scalar(lambda lD: np.sum((cD(lD) - to)**2), bounds=(-5, 3), method="bounded")
    cq = np.array([T(F, lambda q: np.exp(r.x)*np.ones_like(q)) for F in qry]) - tq
    b = check_bounds(G, D)
    return dict(truth_obs=np.round(to, 3), truth_q=np.round(tq, 3), bell=np.round(bell, 3), quad=np.round(quad, 3),
                constD=np.round(cq, 3), bounds={k: round(v, 2) for k, v in b.items()})

if __name__ == "__main__":
    C = dict(wells=[(2.5,3.0,0.0),(6.0,2.5,1.0),(9.5,2.0,0.0)], fc=2.0,
             D=dict(D0=np.sqrt(0.25*1.0), a1=np.log(4)/2, c1=6.0, w1=1.4), obs=[-0.6,0,0.6], qry=[-2,2], qs=2.5, qe=9.5)
    print(screen(C))

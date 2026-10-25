import sys, time, numpy as np
from numba import njit
sys.path.insert(0, "../../../tasks/task-393490/tests")
import generate_data as g
from specs_v2 import SPECS
KT = 4.11
@njit
def fpt(nrep, dt, hx, ag, bg, lam, k12, k21, qs, qe, p1, seed):
    np.random.seed(seed); n = ag.shape[0]; out = np.empty(nrep); sl = np.sqrt(lam); sq = np.sqrt(dt)
    for r in range(nrep):
        q = qs; t = 0.0; z = 0 if np.random.random() < p1 else 1
        while q < qe:
            u = q / hx; i = int(u)
            if i >= n - 1: i = n - 2
            fr = u - i; a = ag[i]*(1-fr)+ag[i+1]*fr; b = bg[i]*(1-fr)+bg[i+1]*fr
            if z == 1: a *= lam; b *= sl
            q = q + a*dt + b*sq*np.random.randn()
            if q < 0: q = -q
            rr = np.random.random()
            if z == 0:
                if rr < k12*dt: z = 1
            else:
                if rr < k21*dt: z = 0
            t += dt
        out[r] = t
    return out
for name in sys.argv[1:]:
    sp = SPECS[name]; G, D = g.G_of(sp), g.D_of(sp); F = sp["fc"]*KT + sp["qry"][1]
    k12, k21 = 1/sp["tau12"], 1/sp["tau21"]; lam = sp["lam"]
    x = np.linspace(0, 12, 24001); U = G(x) - F/KT*x; d = D(x)
    a = -d*np.gradient(U, x) + np.gradient(d, x); b = np.sqrt(2*d)
    T = g.mfpt_switch(G, D, F, sp["qs"], sp["qe"], lam, k12, k21)
    for dt in (0.001, 0.0005):
        t0 = time.time(); ts = fpt(6000, dt, x[1]-x[0], a, b, lam, k12, k21, sp["qs"], sp["qe"], k21/(k12+k21), 3)
        print(f"{name} F={F:.2f} dt={dt}: sim {ts.mean():.2f} +- {ts.std()/np.sqrt(len(ts)):.2f} exact {T:.2f} log10 diff {np.log10(ts.mean()/T):+.4f} ({time.time()-t0:.0f}s)", flush=True)

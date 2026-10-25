"""Population screen for dynamic disorder: D(q) a(t), a in {1, lam}, two-state Markov switching (rates k12, k21).
Exact MFPT of the augmented chain (fine grid) vs quenched / annealed averages and vs the best 1D model with a
constant rescaling calibrated on the three recorded forces."""
import sys, numpy as np
sys.path.insert(0, "../../../tasks/task-393490/tests")
import generate_data as g
KT = 4.11
def chain(G, D, F, qs, qe, lam, k12, k21, M=480, L=12.0):
    h = L / M; x = (np.arange(M) + 0.5) * h; xh = np.arange(1, M) * h
    U = G(x) - F / KT * x; dU = np.diff(U); a = D(xh) / h**2
    def Q(sc):
        up, dn = sc * a * np.exp(-dU / 2), sc * a * np.exp(dU / 2)
        q = np.zeros((M, M)); i = np.arange(M - 1)
        q[i, i+1] = up; q[i+1, i] = dn; q[i, i] -= up; q[i+1, i+1] -= dn
        return q
    ne = int(np.sum(x < qe)); s0 = np.searchsorted(x, qs)
    if k12 is None:
        T = np.linalg.solve(Q(lam)[:ne, :ne], -np.ones(ne)); return T[s0]
    A = np.zeros((2*ne, 2*ne)); Q1, Q2 = Q(1.0)[:ne, :ne], Q(lam)[:ne, :ne]
    A[:ne, :ne] = Q1 - k12*np.eye(ne); A[ne:, ne:] = Q2 - k21*np.eye(ne)
    A[:ne, ne:] = k12*np.eye(ne); A[ne:, :ne] = k21*np.eye(ne)
    T = np.linalg.solve(A, -np.ones(2*ne)); p1 = k21/(k12+k21)
    return p1*T[s0] + (1-p1)*T[ne+s0]
for name in ["hidden_1", "hidden_3", "hidden_6"]:
    sp = g.SPECS[name]; G, D = g.G_of(sp), g.D_of(sp); Fc = sp["fc"]*KT
    obs = [Fc+o for o in sp["obs"]]; qry = [Fc+o for o in sp["qry"]]
    for lam, tau in [(8.0, 300.0), (8.0, 1000.0), (1/6., 500.0), (5.0, 150.0)]:
        k = 1.0/tau
        Tt = {F: chain(G, D, F, sp["qs"], sp["qe"], lam, k, k) for F in obs+qry}
        p1 = 0.5
        Tq = {F: p1*chain(G, D, F, sp["qs"], sp["qe"], 1.0, None, None) + (1-p1)*chain(G, D, F, sp["qs"], sp["qe"], lam, None, None) for F in obs+qry}
        Ta = {F: chain(G, D, F, sp["qs"], sp["qe"], p1*1.0 + (1-p1)*lam, None, None) for F in obs+qry}
        # best 1D model = annealed-shape with a constant factor fitted to the recorded log-times
        c = np.mean([np.log10(Tt[F]) - np.log10(Ta[F]) for F in obs])
        e1d = [np.log10(Ta[F]) + c - np.log10(Tt[F]) for F in qry]
        cq = np.mean([np.log10(Tt[F]) - np.log10(Tq[F]) for F in obs])
        eq = [np.log10(Tq[F]) + cq - np.log10(Tt[F]) for F in qry]
        print(f"{name} lam={lam:.3g} tau={tau:.0f}ms: log10 T rec {[round(np.log10(Tt[F]),2) for F in obs]} qry {[round(np.log10(Tt[F]),2) for F in qry]} | 1D-calibrated err {e1d[0]:+.3f} {e1d[1]:+.3f} | quenched-shape err {eq[0]:+.3f} {eq[1]:+.3f} | raw quenched {np.log10(Tq[qry[0]]/Tt[qry[0]]):+.2f} {np.log10(Tq[qry[1]]/Tt[qry[1]]):+.2f}", flush=True)

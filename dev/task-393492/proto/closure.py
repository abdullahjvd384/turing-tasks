"""Mean-field closure shortcut (an expert-looking approximation): integrate the unrecorded events out in prior
expectation.  Recorded intensity  q [ mu/(1 - n_hh) + sum_j kappa(m_j) psi_h(t - t_j) ],
psi_h = f + n_hh f*f + n_hh^2 f*f*f + ...,  n_hh = (1 - q) E[kappa | m < md] (hidden -> hidden mean offspring).
Fitted by maximum likelihood on the recorded events (kernel tabulated on a grid).
"""
import numpy as np, sys, time
from numba import njit
from scipy.optimize import minimize
from etas_core import bvalue, LN10, em_fit
from sem_proto import simulate_flags

DT = 2e-4
HMAX = 240.0


def psi_table(c, p, H, nhh):
    N = int(HMAX / DT)
    s = (np.arange(N) + 0.5) * DT
    Z = 1 - (1 + H / c) ** (1 - p)
    # cell masses of f (exact integrals), so the convolution keeps mass
    e = np.arange(N + 1) * DT
    Fc = np.where(e <= H, (1 - (1 + np.minimum(e, H) / c) ** (1 - p)) / Z, 1.0)
    w = np.diff(Fc)
    L = 1 << int(np.ceil(np.log2(2 * N)))
    W = np.fft.rfft(w, L)
    # resolvent of cell masses: sum_k nhh^(k-1) w^{*k} = W / (1 - nhh W)
    R = np.fft.irfft(W / (1 - nhh * W), L)[:N]
    cum = np.concatenate([[0.0], np.cumsum(R)])
    return R / DT, cum  # density per day, cumulative mass at cell edges


@njit(cache=False)
def ll_closure(t, m, mu_eff, A, al, md, dens, cum, DT, HMAX, T):
    n = t.size
    ll = 0.0
    N = dens.size
    j0 = 0
    comp = mu_eff * T
    for i in range(n):
        while t[i] - t[j0] > HMAX:
            j0 += 1
        lam = mu_eff
        for j in range(j0, i):
            s = t[i] - t[j]
            if s > 0:
                k = int(s / DT)
                if k < N:
                    lam += A * 10.0 ** (al * (m[j] - md)) * dens[k]
        ll += np.log(lam)
        u = min(T - t[i], HMAX - 1e-9)
        comp += A * 10.0 ** (al * (m[i] - md)) * cum[int(u / DT)]
    return ll - comp


def fit_closure(rt, rm, m0, md, T, H, b, x0):
    q = 10 ** (-b * (md - m0)); dl = md - m0
    def unpack(x):
        mu, K, al, c, p = np.exp(x[0]), np.exp(x[1]), x[2], np.exp(x[3]), 1 + np.exp(x[4])
        # E[kappa | hidden] = K * E[10^{al (m-m0)} | m0<=m<md]
        beta = b * LN10; a = al * LN10
        Eh = beta / (beta - a) * (1 - np.exp(-(beta - a) * dl)) / (1 - np.exp(-beta * dl))
        nhh = (1 - q) * K * Eh
        return mu, K, al, c, p, nhh
    def nll(x):
        mu, K, al, c, p, nhh = unpack(x)
        if nhh >= 0.98 or al >= b or al < 0:
            return 1e12
        dens, cum = psi_table(c, p, H, nhh)
        # recorded intensity: q*mu/(1-nhh) + sum q*K*10^{al(m-m0)} psi
        A = q * K * 10 ** (al * dl)
        return -ll_closure(rt, rm, q * mu / (1 - nhh), A, al, md, dens, cum, DT, HMAX, T)
    r = minimize(nll, x0, method="Nelder-Mead", options=dict(maxiter=1500, xatol=1e-4, fatol=1e-3))
    mu, K, al, c, p, nhh = unpack(r.x)
    return dict(mu=mu, K=K, al=al, c=c, p=p, nhh=nhh, n=K * b / (b - al))


if __name__ == "__main__":
    seed = int(sys.argv[1]); alpha = float(sys.argv[2]); delta = float(sys.argv[3]); ntar = float(sys.argv[4])
    T = float(sys.argv[5]) if len(sys.argv) > 5 else 3650.0
    rng = np.random.default_rng(seed)
    m0, b, c, p, H, mu = 2.0, 1.0, 0.005, 1.15, 30.0, 2.0
    K = ntar * (b - alpha) / b
    t, m, bg = simulate_flags(mu, K, alpha, b, c, p, H, T, m0, rng)
    md = m0 + delta
    rec = m >= md
    rt, rm = t[rec], m[rec]
    fbg_true = bg[rec].mean()
    print(f"seed {seed}: recorded {rec.sum()} fbg_true {fbg_true:.3f} n_true {ntar}", flush=True)
    bh = bvalue(rm, md)
    t0 = time.time()
    thn, _, _ = em_fit(rt, rm, md, T, H)
    q = 10 ** (-bh * delta)
    x0 = np.array([np.log(thn[0] / q), np.log(thn[1] * 10 ** (-thn[2] * delta)), thn[2], np.log(thn[3]), np.log(thn[4] - 1)])
    r = fit_closure(rt, rm, m0, md, T, H, bh, x0)
    fbg = q * r["mu"] * T / rt.size
    print(f"  closure: n {r['n']:.3f} (err {r['n']-ntar:+.3f}) fbg {fbg:.3f} (err {fbg-fbg_true:+.3f}) {r} {time.time()-t0:.0f}s", flush=True)

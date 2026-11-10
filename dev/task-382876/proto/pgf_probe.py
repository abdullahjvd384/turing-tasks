"""Analytic probe: cascade-size tail and reach probabilities under the burst model vs shortcuts."""
import sys, importlib.util
import numpy as np
spec_ = importlib.util.spec_from_file_location("g", "../../../tasks/task-393492/tests/generate_data.py")
g = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(g)
D = 3
KMAX = 41

def mul(a, b):
    return np.convolve(a, b)[:KMAX]

def pexp(a):  # exp of power series with a[0] arbitrary
    a0 = a[0]; x = a.copy(); x[0] = 0.0
    out = np.zeros(KMAX); out[0] = 1.0; term = out.copy()
    for k in range(1, KMAX):
        term = mul(term, x) / k
        if not term.any(): break
        out += term
    return out * np.exp(a0)

def burst_pmf(bl, mode="true"):
    r = np.zeros(KMAX)
    if mode == "meanfield":
        En = g.burst_mean(bl); nu = En - 1
        from scipy.stats import poisson
        r[1:] = poisson.pmf(np.arange(KMAX - 1), nu)
        return r
    if bl["law"] == "poisson":
        from scipy.stats import poisson
        r[1:] = poisson.pmf(np.arange(KMAX - 1), bl["nu"])
    elif bl["law"] == "geom":
        q = 1 / bl["nmean"]; n = np.arange(1, KMAX); r[1:] = q * (1 - q) ** (n - 1)
    else:
        r[1:bl["nmax"] + 1] = 1.0 / bl["nmax"]
    return r

def pn_of(x_series, p, r):
    """(1-p) + p * sum r_n x^n, x a power series."""
    out = np.zeros(KMAX); out[0] = 1 - p
    xp = np.zeros(KMAX); xp[0] = 1.0
    for n in range(1, KMAX):
        xp = mul(xp, x_series)
        if r[n]: out += p * r[n] * xp
    return out

def cascade(B, p, r, mix, own=True):
    z = np.zeros(KMAX); z[1] = 1.0
    G = [z.copy() for _ in range(D)]; Dd = [z.copy() for _ in range(D)]
    for it in range(KMAX + 2):
        Gn = []
        for j in range(D):
            s = np.zeros(KMAX)
            for i in range(D):
                s += B[i, j] * (Dd[i] - np.r_[1.0, np.zeros(KMAX - 1)])
            Gn.append(mul(z, pexp(s)))
        Dn = []
        for i in range(D):
            x = sum(mix[i][k] * Gn[k] for k in range(D))
            Dn.append(mul(Gn[i], pn_of(x, p, r)))
        G, Dd = Gn, Dn
    return Dd if own else G

def hawkes_H(spec):
    B = np.asarray(spec["B"]); bl = spec["burst"]; mix = np.asarray(bl["mix"])
    En = g.burst_mean(bl); M = bl["p"] * En * mix.T
    mu = np.asarray(spec["m"])
    lam = np.linalg.solve(np.eye(D) - (np.eye(D) + M) @ B, (np.eye(D) + M) @ mu)
    dec = mu + B @ lam
    frac = dec / lam
    return B + M * frac[None, :]

def borel(H):
    z = np.zeros(KMAX); z[1] = 1.0
    G = [z.copy() for _ in range(D)]
    for it in range(KMAX + 2):
        G = [mul(z, pexp(sum(H[i, j] * (G[i] - np.r_[1.0, np.zeros(KMAX - 1)]) for i in range(D)))) for j in range(D)]
    return G

def tail(P, K):
    return 1 - P[:K].sum()

for name, spec in g.SPECS.items():
    B = np.asarray(spec["B"]); bl = spec["burst"]; mix = bl["mix"]
    tru = cascade(B, bl["p"], burst_pmf(bl), mix)
    mf = cascade(B, bl["p"], burst_pmf(bl, "meanfield"), mix)
    one = cascade(B, bl["p"], burst_pmf(bl), mix, own=False)
    bo = borel(hawkes_H(spec))
    line = [name]
    for K in (3, 5, 10, 20):
        t = [tail(tru[i], K) for i in range(D)]
        dm = max(abs(tail(mf[i], K) - t[i]) for i in range(D))
        db = max(abs(tail(bo[i], K) - t[i]) for i in range(D))
        do = max(abs(tail(one[i], K) - t[i]) for i in range(D))
        line.append(f"K{K}: t={np.round(t,3)} mf={dm:.3f} bor={db:.3f} one={do:.3f}")
    print("\n   ".join(line))
    # mean check
    print("   mean size true", [round(float((np.arange(KMAX) * tru[i]).sum()), 2) for i in range(D)],
          "borel", [round(float((np.arange(KMAX) * bo[i]).sum()), 2) for i in range(D)])

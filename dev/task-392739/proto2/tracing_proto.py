"""Prototype: multi-type epidemic branching (Hawkes) with a hidden persistent importation level and
genealogy-dependent detection (offspring of detected cases are found by tracing with probability pi1;
everyone else is found by symptoms with probability pi0). Fit the standard multi-type Hawkes (known
generation-interval density, constant importation) to the DETECTED cases by EM and compare with the truth."""
import numpy as np, sys
from scipy.stats import gamma as G
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
K = 2; T = 730.0
A = np.array([[0.35, 0.20], [0.25, 0.30]])           # A[i,j]: type-i infections caused by one type-j infection
gshape, gmean = 3.0, 6.0; gscale = gmean / gshape     # generation interval (days)
base = np.array([0.6, 0.9])                           # importations / day at level 1
pi0, pi1 = 0.25, 0.75                                 # symptom detection; tracing of offspring of detected cases
# hidden persistent level: Markov switching, mean dwell 30 days, lognormal levels
t, L = 0.0, []
while t < T:
    d = rng.exponential(30.0); L.append((t, min(t + d, T), rng.lognormal(0, 0.6))); t += d
ev = []                                                # (time, type, parent index or -1, detected)
for a, b, lev in L:
    for i in range(K):
        n = rng.poisson(base[i] * lev * (b - a))
        for s in rng.uniform(a, b, n): ev.append([s, i, -1, False])
ev.sort(key=lambda e: e[0])
# detection of immigrants, then generations
q = list(range(len(ev)))
for k in q: pass
for e in ev: e[3] = rng.random() < pi0
frontier = list(range(len(ev)))
while frontier:
    new = []
    for p in frontier:
        tp, j, _, dp = ev[p]
        for i in range(K):
            for _ in range(rng.poisson(A[i, j])):
                tc = tp + rng.gamma(gshape, gscale)
                if tc < T:
                    det = rng.random() < (pi1 + (1 - pi1) * pi0 if dp else pi0)
                    ev.append([tc, i, p, det]); new.append(len(ev) - 1)
    frontier = new
ev = np.array([(e[0], e[1], e[3]) for e in ev]); ev = ev[np.argsort(ev[:, 0])]
obs = ev[ev[:, 2] == 1]; tt = obs[:, 0]; ty = obs[:, 1].astype(int)
print(f"infections {len(ev)}, detected {len(obs)} ({len(obs)/len(ev):.2f}); true rho {max(abs(np.linalg.eigvals(A))):.3f}")
# EM for a K-type Hawkes with known gamma kernel and constant background, on detected cases
def em(tt, ty, iters=300):
    n = len(tt); mu = np.full(K, n / (K * T)); Ah = np.full((K, K), 0.2)
    # candidate parents within 60 days
    lo = np.searchsorted(tt, tt - 60.0)
    pairs = [(c, p) for c in range(n) for p in range(lo[c], c)]
    C = np.array([c for c, _ in pairs]); P = np.array([p for _, p in pairs])
    gv = G.pdf(tt[C] - tt[P], gshape, scale=gscale)
    comp = G.cdf(T - tt, gshape, scale=gscale)          # kernel mass inside the window per parent
    for _ in range(iters):
        lam_p = Ah[ty[C], ty[P]] * gv
        tot = mu[ty].copy(); np.add.at(tot, C, lam_p)
        w = lam_p / tot[C]; wb = mu[ty] / tot
        mu = np.array([wb[ty == i].sum() / T for i in range(K)])
        num = np.zeros((K, K)); np.add.at(num, (ty[C], ty[P]), w)
        den = np.array([comp[ty == j].sum() for j in range(K)])
        Ah = num / den[None, :]
    return mu, Ah
mu, Ah = em(tt, ty)
print("A true\n", A, "\nA naive (detected cases)\n", Ah.round(3), "\nnaive rho", round(max(abs(np.linalg.eigvals(Ah))), 3))
# alternative shortcut: detection independent of genealogy -> thinned Hawkes with constant pi; crude rescale
pbar = len(obs) / len(ev)
print("naive / mean detection", (Ah / pbar).round(3))

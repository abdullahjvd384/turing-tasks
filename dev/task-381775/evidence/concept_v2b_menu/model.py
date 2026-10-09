"""#381775 v2b — hidden-structure count forecasting with a stated MENU of structures.

Weekly counts for U units:
  y[u,t] ~ NegBin(mean mu[u,t], size k[regime(u,t)])
  log mu[u,t] = log E[u,t] + a[u] + s1 sin(2 pi t/52) + c1 cos(2 pi t/52) + z[t] + g[cl(u), t] + L[u,t]
Menu (each panel switches a subset on):
  (a) regimes : per-unit 2-state Markov chain changing the NB size only (k_calm vs k_turb)
  (b) common  : z[t] AR(1), shared by all units
  (c) groups  : G hidden clusters, each with its own AR(1) shock g[c, t]
  (d) levels  : per-unit level offset L on a fixed grid; each week w.p. h it jumps to a fresh draw
                from the grid prior (abrupt, lasting change), starting at 0

Ceiling = Bayes predictive of the true model: Rao-Blackwellised particle filter. Particles carry the
continuous shocks (z and the G group shocks); inside each particle every unit's discrete state
(regime x level offset) is filtered exactly. The NB normalising constants are precomputed.
"""
import numpy as np
from numba import njit
from scipy.special import gammaln

LGRID = np.linspace(-0.6, 0.6, 13)


def lgrid_prior(sd):
    p = np.exp(-0.5 * (LGRID / sd) ** 2)
    return p / p.sum()


def simulate(rng, U=40, T=416, regimes=None, common=None, groups=None, levels=None, base=20.0, s1=0.25, c1=0.10):
    """regimes = dict(k_calm, k_turb, p_cc, p_tt) | common = dict(rho, tau) |
    groups = dict(G, rho, tau) | levels = dict(h, sd). Absent feature -> None."""
    a = np.log(base) + rng.normal(0, 0.5, U)
    E = np.exp(rng.normal(0, 0.2, U))[:, None] * (1 + 0.002 * np.arange(T))[None, :]
    t = np.arange(T)
    season = s1 * np.sin(2 * np.pi * t / 52) + c1 * np.cos(2 * np.pi * t / 52)

    def ar1(rho, tau, n):
        x = np.zeros(n)
        x[0] = rng.normal(0, tau)
        for i in range(1, n):
            x[i] = rho * x[i - 1] + rng.normal(0, tau * np.sqrt(1 - rho * rho))
        return x

    z = ar1(common["rho"], common["tau"], T) if common else np.zeros(T)
    G = groups["G"] if groups else 1
    cl = rng.integers(0, G, U) if groups else np.zeros(U, int)
    if groups:                                   # make every group non-empty
        cl[:G] = np.arange(G)
        rng.shuffle(cl)
    g = np.stack([ar1(groups["rho"], groups["tau"], T) for _ in range(G)]) if groups else np.zeros((1, T))
    Lidx = np.full((U, T), len(LGRID) // 2)
    if levels:
        pr = lgrid_prior(levels["sd"])
        for u in range(U):
            for i in range(1, T):
                Lidx[u, i] = rng.choice(len(LGRID), p=pr) if rng.uniform() < levels["h"] else Lidx[u, i - 1]
    L = LGRID[Lidx]
    r = np.zeros((U, T), int)
    if regimes:
        pcc, ptt = regimes["p_cc"], regimes["p_tt"]
        r[:, 0] = rng.uniform(size=U) < (1 - pcc) / (2 - pcc - ptt)
        for i in range(1, T):
            stay = np.where(r[:, i - 1] == 1, ptt, pcc)
            r[:, i] = np.where(rng.uniform(size=U) >= stay, 1 - r[:, i - 1], r[:, i - 1])
        k = np.where(r == 1, regimes["k_turb"], regimes["k_calm"])
    else:
        k = np.full((U, T), 40.0)
    m0 = E * np.exp(a[:, None] + season[None, :])
    mu = m0 * np.exp(z[None, :] + g[cl, :] + L)
    y = rng.poisson(rng.gamma(k, mu / k))
    spec = dict(regimes=regimes, common=common, groups=groups, levels=levels)
    return dict(y=y, E=E, m0=m0, cl=cl, spec=spec)


def filter_inputs(spec, cl):
    """Arrays for rbpf from a structure spec (true or estimated)."""
    R = spec.get("regimes")
    ks = np.array([R["k_calm"], R["k_turb"]]) if R else np.array([40.0])
    Pr = np.array([[R["p_cc"], 1 - R["p_cc"]], [1 - R["p_tt"], R["p_tt"]]]) if R else np.ones((1, 1))
    pr0 = np.array([(1 - R["p_tt"]) / (2 - R["p_cc"] - R["p_tt"]),           # stationary (calm, turbulent)
                    (1 - R["p_cc"]) / (2 - R["p_cc"] - R["p_tt"])]) if R else np.ones(1)
    Lv = spec.get("levels")
    if Lv:
        lg, lp, h = LGRID.copy(), lgrid_prior(Lv["sd"]), Lv["h"]
        l0 = np.zeros(len(LGRID)); l0[len(LGRID) // 2] = 1.0
    else:
        lg, lp, h, l0 = np.zeros(1), np.ones(1), 0.0, np.ones(1)
    C, Gp = spec.get("common"), spec.get("groups")
    G = Gp["G"] if Gp else 1
    shocks = np.array([C["rho"] if C else 0.0, C["tau"] if C else 0.0,
                       Gp["rho"] if Gp else 0.0, Gp["tau"] if Gp else 0.0])
    return ks, Pr, pr0, lg, lp, l0, h, shocks, G, (cl if Gp else np.zeros_like(cl))


@njit(cache=False)
def rbpf(y, m0, ks, Pr, pr0, lg, lp, l0, h, shocks, G, cl, M, seed):
    """Causal one-step predictive log-density lp_out[u,t] under the structured model."""
    np.random.seed(seed)
    U, T = y.shape
    R, NL = ks.shape[0], lg.shape[0]
    S = R * NL
    out = np.zeros((U, T))
    rho_c, tau_c, rho_g, tau_g = shocks[0], shocks[1], shocks[2], shocks[3]
    zc = np.zeros(M)
    zg = np.zeros((M, G))
    for m in range(M):
        zc[m] = np.random.normal() * tau_c
        for c in range(G):
            zg[m, c] = np.random.normal() * tau_g
    w = np.full(M, 1.0 / M)
    q = np.zeros((M, U, S))                     # predictive state probabilities (regime-major)
    for m in range(M):
        for u in range(U):
            for r in range(R):
                for l in range(NL):
                    q[m, u, r * NL + l] = pr0[r] * l0[l]
    const = np.zeros(R)
    lik = np.zeros(S)
    sc = tau_c * np.sqrt(max(1 - rho_c * rho_c, 0.0))
    sg = tau_g * np.sqrt(max(1 - rho_g * rho_g, 0.0))
    for t in range(T):
        if t > 0:
            for m in range(M):
                zc[m] = rho_c * zc[m] + sc * np.random.normal()
                for c in range(G):
                    zg[m, c] = rho_g * zg[m, c] + sg * np.random.normal()
        pred = np.zeros(U)
        logw = np.log(w + 1e-300)
        for u in range(U):
            yy = y[u, t]
            for r in range(R):
                const[r] = np.math.lgamma(yy + ks[r]) - np.math.lgamma(ks[r]) - np.math.lgamma(yy + 1.0)
            for m in range(M):
                base = m0[u, t] * np.exp(zc[m] + zg[m, cl[u]])
                tot = 0.0
                for r in range(R):
                    k = ks[r]
                    for l in range(NL):
                        mu = base * np.exp(lg[l])
                        v = np.exp(const[r] + k * np.log(k / (k + mu)) + yy * np.log(mu / (k + mu)))
                        lik[r * NL + l] = v
                        tot += q[m, u, r * NL + l] * v
                pred[u] += w[m] * tot
                logw[m] += np.log(tot + 1e-300)
                # posterior then one-step state transition (regime Markov x level jump)
                post = np.empty(S)
                for s in range(S):
                    post[s] = q[m, u, s] * lik[s] / (tot + 1e-300)
                # level kernel (1-h) I + h 1 lp^T applied per regime in O(NL), then the regime chain
                for r in range(R):
                    tot_r = 0.0
                    for l in range(NL):
                        tot_r += post[r * NL + l]
                    for l in range(NL):
                        post[r * NL + l] = (1 - h) * post[r * NL + l] + h * lp[l] * tot_r
                for r2 in range(R):
                    for l2 in range(NL):
                        acc = 0.0
                        for r in range(R):
                            acc += Pr[r, r2] * post[r * NL + l2]
                        q[m, u, r2 * NL + l2] = acc
        for u in range(U):
            out[u, t] = np.log(pred[u] + 1e-300)
        mx = logw.max()
        w = np.exp(logw - mx)
        w /= w.sum()
        if 1.0 / (w * w).sum() < 0.5 * M:
            cs = np.cumsum(w)
            u0 = np.random.uniform() / M
            idx = np.empty(M, np.int64)
            j = 0
            for i in range(M):
                pos = u0 + i / M
                while cs[j] < pos and j < M - 1:
                    j += 1
                idx[i] = j
            zc = zc[idx].copy()
            zg = zg[idx].copy()
            q = q[idx].copy()
            w = np.full(M, 1.0 / M)
    return out


def nb_logpmf(y, mu, k):
    return gammaln(y + k) - gammaln(k) - gammaln(y + 1) + k * np.log(k / (k + mu)) + y * np.log(mu / (k + mu))

"""Prototype simulator: ETAS with truncated Gutenberg-Richter magnitudes, truncated Omori-Utsu delays,
a hidden background level, and short-term aftershock incompleteness (Helmstetter et al. 2006 form).

Units: time in days, relative magnitude m = M - M_MIN (M_MIN = 2.0).
Complete process (cluster representation):
  background: Cox process mu0 * L(t), L mean-1 hidden level (jump / log-OU)
  magnitudes: exponential(beta) truncated to [0, MMAX]
  offspring of an event with magnitude m: Poisson(K exp(alpha m)) at delays with density
      g(s) ~ (1 + s/c)^(-p), 0 <= s <= TT
Recording (STAI): processed in time order; event k is missing if some earlier RECORDED event l has
      m_k < min(m_l, m_l - delta - kappa * log10(t_k - t_l)).
"""
import numpy as np

M_MIN = 2.0


def gr_sample(rng, n, beta, mmax):
    u = rng.random(n)
    return -np.log1p(-u * (1.0 - np.exp(-beta * mmax))) / beta


def omori_sample(rng, n, c, p, tt):
    u = rng.random(n)
    a = 1.0 - (1.0 + tt / c) ** (1.0 - p)
    return c * ((1.0 - u * a) ** (1.0 / (1.0 - p)) - 1.0)


def mean_prod(alpha, beta, mmax):
    """E[exp(alpha m)] under the truncated GR law."""
    d = beta - alpha
    return beta * (1.0 - np.exp(-d * mmax)) / (d * (1.0 - np.exp(-beta * mmax)))


def level_path(rng, T, form, sd, tau, dt=0.01):
    """Return (grid times, level values) piecewise constant on dt grid (days)."""
    n = int(np.ceil(T / dt)) + 1
    tg = np.arange(n) * dt
    if form == "jump":
        L = np.empty(n)
        nsw = rng.poisson(T / tau)
        sw = np.sort(rng.random(nsw) * T)
        vals = np.exp(sd * rng.standard_normal(nsw + 1) - sd * sd / 2)
        idx = np.searchsorted(sw, tg, side="right")
        L = vals[idx]
    elif form == "logou":
        phi = np.exp(-dt / tau)
        z = np.empty(n)
        z[0] = rng.standard_normal()
        e = rng.standard_normal(n)
        s = np.sqrt(1 - phi * phi)
        for i in range(1, n):
            z[i] = phi * z[i - 1] + s * e[i]
        L = np.exp(sd * z - sd * sd / 2)
    else:
        L = np.ones(n)
    return tg, L


def simulate(seed, T, mu0, K, alpha, beta, mmax, c, p, tt, level, delta, kappa):
    rng = np.random.default_rng(seed)
    tg, L = level_path(rng, T, level["form"], level["sd"], level["tau"])
    dt = tg[1] - tg[0]
    # background: Poisson counts per grid cell
    cnt = rng.poisson(mu0 * L[:-1] * dt)
    tb = np.repeat(tg[:-1], cnt) + rng.random(cnt.sum()) * dt
    times = [tb]
    mags = [gr_sample(rng, tb.size, beta, mmax)]
    parent = [np.full(tb.size, -1, dtype=np.int64)]
    gen_t, gen_m = times[0], mags[0]
    offset = 0
    gen_idx = np.arange(tb.size)
    total = tb.size
    while gen_t.size:
        nk = rng.poisson(K * np.exp(alpha * gen_m))
        tot = nk.sum()
        if tot == 0:
            break
        pt = np.repeat(gen_t, nk)
        par = np.repeat(gen_idx, nk)
        ct = pt + omori_sample(rng, tot, c, p, tt)
        keep = ct < T
        ct, par = ct[keep], par[keep]
        cm = gr_sample(rng, ct.size, beta, mmax)
        times.append(ct)
        mags.append(cm)
        parent.append(par)
        gen_idx = np.arange(total, total + ct.size)
        total += ct.size
        gen_t, gen_m = ct, cm
    t = np.concatenate(times)
    m = np.concatenate(mags)
    par = np.concatenate(parent)
    order = np.argsort(t, kind="stable")
    inv = np.empty_like(order)
    inv[order] = np.arange(order.size)
    t, m, par = t[order], m[order], par[order]
    par = np.where(par >= 0, inv[np.maximum(par, 0)], -1)
    rec = stai(t, m, delta, kappa)
    return dict(t=t, m=m, parent=par, rec=rec, tg=tg, L=L)


def stai(t, m, delta, kappa):
    """Sequential masking by earlier recorded events."""
    n = t.size
    rec = np.ones(n, dtype=bool)
    act_t, act_m, act_end = [], [], []
    for k in range(n):
        tk, mk = t[k], m[k]
        h = -1.0
        j = 0
        while j < len(act_t):
            if tk - act_t[j] > act_end[j]:
                act_t.pop(j); act_m.pop(j); act_end.pop(j)
                continue
            d = tk - act_t[j]
            hl = act_m[j] if d <= 0 else min(act_m[j], act_m[j] - delta - kappa * np.log10(d))
            if hl > h:
                h = hl
            j += 1
        if mk < h:
            rec[k] = False
        else:
            act_t.append(tk); act_m.append(mk)
            act_end.append(10.0 ** ((mk - delta) / kappa))
    return rec

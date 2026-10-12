"""Simulator of mock surveys for validating the estimator."""
import numpy as np, json, math


def s_soft(eta, s_hi=0.38, slope=0.9, knee=2.45, width=0.08):
    # scatter sd: flat s_hi at high eta, rising linearly below the knee
    x = (knee - np.asarray(eta, float)) / width
    return s_hi + slope * width * np.logaddexp(0.0, x)


def s_lin(eta, s0=0.42, s1=-0.35):
    return np.clip(s0 + s1 * (np.asarray(eta, float) - 2.5), 0.12, 2.0)


def s_const(eta, s0=0.4):
    return np.full_like(np.asarray(eta, float), s0)


def s_explin(eta, s0=0.40, k=-1.0):
    return s0 * np.exp(k * (np.asarray(eta, float) - 2.5))


def s_bump(eta, s0=0.35, amp=0.25, c=2.3, w=0.12):
    return s0 + amp * np.exp(-0.5 * ((np.asarray(eta, float) - c) / w) ** 2)


# ---- standardised (mean 0, sd 1) shape samplers: z = shape(eta, rng) ----
def z_gauss(eta, rng):
    return rng.standard_normal(len(eta))


def make_skewnorm(alpha_fn):
    def f(eta, rng):
        al = alpha_fn(eta)
        d = al / np.sqrt(1 + al * al)
        u0 = rng.standard_normal(len(eta))
        u1 = rng.standard_normal(len(eta))
        zz = d * np.abs(u0) + np.sqrt(1 - d * d) * u1
        mean = d * math.sqrt(2 / math.pi)
        sd = np.sqrt(1 - 2 * d * d / math.pi)
        return (zz - mean) / sd
    return f


def make_mix2(w1, m1, s1, m2, s2):
    mean = w1 * m1 + (1 - w1) * m2
    var = w1 * (s1 ** 2 + m1 ** 2) + (1 - w1) * (s2 ** 2 + m2 ** 2) - mean ** 2

    def f(eta, rng):
        n = len(eta)
        c = rng.random(n) < w1
        zz = np.where(c, m1 + s1 * rng.standard_normal(n), m2 + s2 * rng.standard_normal(n))
        return (zz - mean) / math.sqrt(var)
    return f


def make_t(nu):
    sd = math.sqrt(nu / (nu - 2.0))

    def f(eta, rng):
        return rng.standard_t(nu, len(eta)) / sd
    return f


def z_uniform(eta, rng):
    return (rng.random(len(eta)) - 0.5) * math.sqrt(12.0)


def make_lognorm(sig, sign=1.0):
    mean = math.exp(sig * sig / 2)
    sd = math.sqrt((math.exp(sig * sig) - 1) * math.exp(sig * sig))

    def f(eta, rng):
        return sign * (np.exp(sig * rng.standard_normal(len(eta))) - mean) / sd
    return f


def make_laplace_asym(k):
    def f(eta, rng):
        n = len(eta)
        e1 = rng.exponential(1.0, n) / k
        e2 = rng.exponential(1.0, n) * k
        zz = e1 - e2
        mean = 1.0 / k - k
        sd = math.sqrt(1.0 / k ** 2 + k ** 2)
        return (zz - mean) / sd
    return f


def make_mix_eta(fa, fb, wfn):
    # shape changes with eta: mixture weight depends on eta (both standardised, mean 0, sd 1)
    def f(eta, rng):
        c = rng.random(len(eta)) < wfn(eta)
        return np.where(c, fa(eta, rng), fb(eta, rng))
    return f


def make_table_shape(eta_grid, qtab):
    """Scatter given by a quantile table qtab[j, k] (already in magnitudes); use with s = ones."""
    nu = qtab.shape[1] - 1
    e0 = eta_grid[0]
    he = eta_grid[1] - eta_grid[0]

    def f(eta, rng):
        j = np.clip(np.round((eta - e0) / he).astype(int), 0, len(eta_grid) - 1)
        u = rng.random(len(eta)) * nu
        k = np.minimum(u.astype(int), nu - 1)
        fr = u - k
        return qtab[j, k] * (1 - fr) + qtab[j, k + 1] * fr
    return f


# ---- line-width functions: sampler eta = phi(n, rng) ----
def phi_gauss(mu=2.25, sd=0.25):
    return lambda n, rng: mu + sd * rng.standard_normal(n)


def phi_schechter(alpha=-0.6, etas=2.45, k=3.0, lo=1.6, hi=3.2):
    g = np.linspace(lo, hi, 3201)
    dens = 10 ** (alpha * (g - etas) * k) * np.exp(-10 ** (k * (g - etas)))
    cdf = np.cumsum(dens)
    cdf /= cdf[-1]
    return lambda n, rng: np.interp(rng.random(n), cdf, g)


def phi_table(grid, dens):
    cdf = np.cumsum(dens)
    cdf = cdf / cdf[-1]
    return lambda n, rng: np.interp(rng.random(n), cdf, grid)


def phi_mix(mu1=2.15, sd1=0.2, mu2=2.55, sd2=0.1, w=0.7):
    def f(n, rng):
        c = rng.random(n) < w
        return np.where(c, mu1 + sd1 * rng.standard_normal(n), mu2 + sd2 * rng.standard_normal(n))
    return f


def err_sampler_default(n, rng, wmin=0.015):
    me = rng.uniform(0.03, 0.08, n)
    le = wmin * np.exp(np.abs(rng.normal(0, 0.75, n)))
    le = np.minimum(le, wmin * 4.1)
    return np.round(me, 3), np.round(le, 4)


def simulate(spec, seed):
    rng = np.random.default_rng(seed)
    a, b = spec['a'], spec['b']
    sv = spec['survey']
    sigv = sv['sigma_v']
    mlim = sv['mag_limit']
    czmin = sv['cz_min']
    czmax = sv['cz_max']
    N = spec.get('N', 11000)
    rmax = czmax + 7 * sigv
    out = {k: [] for k in ['cz', 'mag', 'mag_err', 'logw', 'logw_err']}
    got = 0
    batch = 3_000_000
    while got < N:
        eta = spec['phi'](batch, rng)
        r = rmax * rng.random(batch) ** (1.0 / 3.0)
        s = spec['s'](eta)
        z = spec['shape'](eta, rng)
        M = a + b * (eta - 2.5) + s * z
        mtrue = M + 5 * np.log10(r) + 15
        keep = mtrue < mlim + 0.6
        eta = eta[keep]
        r = r[keep]
        mtrue = mtrue[keep]
        n = len(eta)
        if 'err_table' in spec:
            et = spec['err_table']
            k = rng.integers(0, len(et[0]), n)
            me = et[0][k]
            le = et[1][k] * spec.get('err_scale', 1.0)
        else:
            me, le = err_sampler_default(n, rng, spec.get('wmin', 0.015))
        mag = mtrue + me * rng.standard_normal(n)
        cz = r + sigv * rng.standard_normal(n)
        sel = (mag <= mlim) & (cz >= czmin) & (cz <= czmax)
        lw = eta[sel] + le[sel] * rng.standard_normal(int(sel.sum()))
        out['cz'].append(cz[sel])
        out['mag'].append(mag[sel])
        out['mag_err'].append(me[sel])
        out['logw'].append(lw)
        out['logw_err'].append(le[sel])
        got += int(sel.sum())
    d = {k: np.concatenate(v)[:N] for k, v in out.items()}
    d['cz'] = np.round(d['cz'], 1)
    d['mag'] = np.round(d['mag'], 3)
    d['logw'] = np.round(d['logw'], 4)
    return d


def true_quantiles(spec, seed=12345, n=2_000_000):
    rng = np.random.default_rng(seed)
    res = []
    for eta0 in (2.3, 2.7):
        eta = np.full(n, eta0)
        eps = spec['s'](eta) * spec['shape'](eta, rng)
        res.append([float(np.quantile(eps, 0.1)), float(np.quantile(eps, 0.9)), float(eps.mean()), float(eps.std())])
    return res


def make_beta(pa_fn, pb_fn):
    """Standardised Beta(pa(eta), pb(eta)) scatter (bounded support, skew set by pa-pb)."""
    def f(eta, rng):
        pa = pa_fn(eta)
        pb = pb_fn(eta)
        u = rng.beta(pa, pb)
        mean = pa / (pa + pb)
        var = pa * pb / ((pa + pb) ** 2 * (pa + pb + 1))
        return (u - mean) / np.sqrt(var)
    return f


def make_gennorm(p):
    """Standardised generalised normal exp(-|z|^p)."""
    from math import gamma
    sd = math.sqrt(gamma(3.0 / p) / gamma(1.0 / p))

    def f(eta, rng):
        n = len(eta)
        g = rng.gamma(1.0 / p, 1.0, n) ** (1.0 / p)
        sgn = np.where(rng.random(n) < 0.5, -1.0, 1.0)
        return sgn * g / sd
    return f


def s_table(grid, vals):
    return lambda eta: np.interp(np.asarray(eta, float), grid, vals)

"""Simulator of selectively published literatures."""
import numpy as np


def draw_s(rng, n, kind):
    if kind == "unif":
        return rng.uniform(0.1, 0.5, n)
    if kind == "low":  # concentrated near 0.1-0.2
        return 0.1 + 0.4 * rng.beta(1.2, 4, n)
    if kind == "high":
        return 0.1 + 0.4 * rng.beta(3, 1.5, n)
    if kind == "bimodal":
        a = 0.1 + 0.4 * rng.beta(1.0, 12, n)
        b = 0.1 + 0.4 * rng.beta(8, 4, n)
        return np.where(rng.random(n) < 0.55, a, b)
    if kind == "mid":
        return 0.1 + 0.4 * rng.beta(3, 3, n)
    raise ValueError(kind)


def draw_theta(rng, n, kind):
    """returns draws and the true mean"""
    if kind == "normal":
        return rng.normal(0.3, 0.2, n), 0.3
    if kind == "narrow":
        return rng.normal(0.2, 0.05, n), 0.2
    if kind == "spike0":  # 60% nulls at 0, 40% N(0.5,0.15)
        z = rng.random(n) < 0.6
        return np.where(z, 0.0, rng.normal(0.5, 0.15, n)), 0.4 * 0.5
    if kind == "negmix":  # 20% N(-0.5,0.2), 80% N(0.4,0.2)
        z = rng.random(n) < 0.2
        return np.where(z, rng.normal(-0.5, 0.2, n), rng.normal(0.4, 0.2, n)), 0.2 * -0.5 + 0.8 * 0.4
    if kind == "skew":  # gamma shifted
        x = rng.gamma(2.0, 0.15, n) - 0.1
        return x, 2 * 0.15 - 0.1
    if kind == "lognorm":
        x = np.exp(rng.normal(-1.5, 0.7, n))
        return x, np.exp(-1.5 + 0.49 / 2)
    if kind == "heavy":  # t3 scaled
        x = 0.25 + 0.15 * rng.standard_t(3, n)
        return x, 0.25
    if kind == "unif":
        return rng.uniform(-0.3, 0.9, n), 0.3
    if kind == "two":  # two point masses-ish
        z = rng.random(n) < 0.5
        return np.where(z, rng.normal(0.1, 0.03, n), rng.normal(0.7, 0.03, n)), 0.4
    if kind == "negskew":
        x = 0.6 - rng.gamma(1.5, 0.2, n)
        return x, 0.6 - 0.3
    if kind == "zero":
        return rng.normal(0.0, 0.1, n), 0.0
    if kind == "negmean":
        return rng.normal(-0.1, 0.3, n), -0.1
    if kind == "mix3":  # nulls, small, large
        u = rng.random(n)
        x = np.where(u < 0.4, rng.normal(0, 0.02, n), np.where(u < 0.8, rng.normal(0.25, 0.1, n), rng.normal(0.7, 0.15, n)))
        return x, 0.4 * 0.25 + 0.2 * 0.7
    if kind == "wide":
        return rng.normal(0.2, 0.5, n), 0.2
    raise ValueError(kind)


def pfun(t, kind):
    t = np.asarray(t)
    if kind == "step196":
        return np.where(np.abs(t) > 1.96, 1.0, 0.2)
    if kind == "onesided":
        return np.where(t > 1.645, 1.0, np.where(t > 0, 0.4, 0.15))
    if kind == "lit1":
        return np.where(t > 1.28, 1.0, np.where(t > 0, 0.5, 0.12))
    if kind == "lit3":
        return np.where(t > 2.8, 1.0, 0.27)
    if kind == "logistic":
        return 0.1 + 0.9 / (1 + np.exp(-2.0 * (t - 1.5)))
    if kind == "smooth":
        return 0.12 + 0.88 * np.exp(-0.5 * np.maximum(2.2 - t, 0) ** 2 / 0.8 ** 2)
    if kind == "nonmono":  # favours significant positive, penalises huge
        base = np.where(t > 1.96, 1.0, 0.25)
        return np.where(t > 5, 0.5, base)
    if kind == "neg":  # negative results also published, two-sided with asymmetry
        return np.where(t > 1.96, 1.0, np.where(t < -1.96, 0.5, 0.15))
    if kind == "multi":
        return np.where(t > 2.576, 1.0, np.where(t > 1.96, 0.7, np.where(t > 1.645, 0.4, 0.12)))
    if kind == "lit2":
        return 0.15 + 0.85 / (1 + np.exp(-(t - 1.9) / 0.45))
    if kind == "twosmooth":
        return 0.12 + 0.88 / (1 + np.exp(-(np.abs(t) - 1.8) / 0.3))
    if kind == "linramp":  # linear in t between 0 and 3
        return np.clip(0.1 + 0.3 * t, 0.1, 1.0)
    if kind == "pvalue":  # decreasing in one-sided p-value
        from scipy.stats import norm
        return np.maximum(0.1, 1 - 1.8 * norm.sf(t))
    if kind == "logi25":
        return 0.25 + 0.75 / (1 + np.exp(-(t - 1.8) / 0.5))
    if kind == "probit2":
        from scipy.stats import norm
        return 0.2 + 0.8 * norm.cdf((t - 2.0) / 0.8)
    if kind == "logi10":
        return 0.1 + 0.9 / (1 + np.exp(-(t - 2.0) / 0.45))
    if kind == "none":
        return np.ones_like(t, dtype=float)
    if kind == "odd":
        return np.where((t > 0.7) & (t < 3.3), 1.0, 0.3)
    raise ValueError(kind)


def simulate(seed, gkind, pkind, skind, npub=11000):
    rng = np.random.default_rng(seed)
    ys = []; ss = []; tot = 0
    while tot < npub:
        m = 50000
        s = draw_s(rng, m, skind)
        th, mean = draw_theta(rng, m, gkind)
        y = th + s * rng.standard_normal(m)
        keep = rng.random(m) < pfun(y / s, pkind)
        ys.append(y[keep]); ss.append(s[keep]); tot += keep.sum()
    y = np.concatenate(ys)[:npub]; s = np.concatenate(ss)[:npub]
    return y, s, mean

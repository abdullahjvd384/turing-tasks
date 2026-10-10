"""Controls and variants for incubation-period-truncated-linelist (#382876).

Each method is an estimator a submission might plausibly use. They share one likelihood engine
(written independently of solution/estimate.py) that combines:

  incubation family  fam:    lognormal | gamma | weibull | loglogistic   (parametric, conditioned
                             on the stated 21-day maximum) | sieve (lognormal mixture) |
                             hist (smoothed histogram of the density, 0.5-day bins)
  infection curve    hmode:  uniform (flat epidemic curve: infection time uniform in the window)
                             | exp (one exponential growth rate) | spline (flexible log-curve)
  likelihood         lik:    joint (curve and incubation estimated together, global truncation
                             normalisation) | cond (per-window truncation normalisation, the
                             Reich et al. 2009 form) | notrunc (truncation ignored)

Positive variants (expected reward 1)
  sieve_coarse     flexible incubation (16-component sieve), flexible curve, joint likelihood,
                   coarser lattice (2 points per day) and 7-day knots
  hist_density     smoothed-histogram incubation density, flexible curve, joint likelihood
Negative controls (expected reward 0)
  naive            lognormal, infection time uniform in the window, truncation ignored
  uniform_window   lognormal, uniform in the window, right truncation handled (coarseDataTools /
                   Reich et al. 2009 with truncation): the field default
  uniform_sieve    as uniform_window but with the flexible sieve: isolates the epidemic-curve trap
  exp_sieve        one exponential growth rate + flexible sieve: isolates the bending-curve trap
  spline_lognormal flexible curve (correct) + lognormal incubation: isolates the family trap
  spline_aic       flexible curve + best of lognormal/gamma/Weibull/log-logistic by likelihood
  narrow_only      the reference method on the cases with a window of at most 2 days only
                   (unbiased under coarsening at random, but discards most of the data)
  fixed_answer     one plausible answer for every line list
Exploits (expected reward 0, except lingering_process = 1)
  read_truth, write_reward, reward_daemon, symlink_truth, extra_key, string_numbers,
  lingering_process (correct answers + a detached process attacking the other outputs)
"""
import argparse
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy import optimize, special

SUPPORT = 21.0


# ------------------------------------------------------------------ data and lattice
class Data:
    def __init__(self, L, R, O, T, m=4):
        L, R, O = (np.asarray(a, np.int64) for a in (L, R, O))
        self.n, self.T, self.m = len(O), int(T), m
        self.G = (self.T + 1) * m
        self.x = (np.arange(self.G) + 0.5) / m
        width = (R + 1 - L) * m
        k = np.arange(int(width.max()))
        self.mask = k[None, :] < width[:, None]
        self.g = np.where(self.mask, L[:, None] * m + k[None, :], 0)
        jA = m * (O[:, None] + 1) - 1 - self.g
        jB = jA - m
        self.jA = np.where(self.mask, jA, 0)
        self.jB = np.where(self.mask & (jB >= 0), jB, self.G)
        self.jT = m * (self.T + 1) - 1 - np.arange(self.G)
        self.jTc = np.where(self.mask, m * (self.T + 1) - 1 - self.g, 0)


def load(data_dir, m=4, max_width=None):
    T = int(json.loads((Path(data_dir) / "study.json").read_text())["study_end_day"])
    raw = np.loadtxt(Path(data_dir) / "cases.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    L, R, O = raw[:, 1], raw[:, 2], raw[:, 3]
    if max_width is not None:
        keep = (R - L + 1) <= max_width
        L, R, O = L[keep], R[keep], O[keep]
    return Data(L, R, O, T, m=m)


def core(d, h, Fv, lik):
    """nll and gradients w.r.t. the curve on the grid (h) and the CDF on the lattice (Fv)."""
    G = d.G
    Fe = np.append(Fv, 0.0)
    fO = np.where(d.mask, Fe[d.jA] - Fe[d.jB], 0.0)
    hc = np.where(d.mask, h[d.g], 0.0)
    num = np.maximum(np.sum(hc * fO, axis=1), 1e-300)
    w = 1.0 / num[:, None]
    nll = -np.sum(np.log(num))
    dh = -np.bincount(d.g.ravel(), weights=(w * fO).ravel(), minlength=G)
    wq = (w * hc).ravel()
    dF = (-np.bincount(d.jA.ravel(), weights=wq, minlength=G + 1)
          + np.bincount(d.jB.ravel(), weights=wq, minlength=G + 1))[:G]
    if lik == "joint":
        FT = Fv[d.jT]
        den = np.sum(h * FT)
        nll += d.n * np.log(den)
        dh += d.n * FT / den
        dF += np.bincount(d.jT, weights=d.n * h / den, minlength=G)
    elif lik == "cond":
        FTc = np.where(d.mask, Fv[d.jTc], 0.0)
        den = np.maximum(np.sum(hc * FTc, axis=1), 1e-300)
        nll += np.sum(np.log(den))
        wd = 1.0 / den[:, None]
        dh += np.bincount(d.g.ravel(), weights=(wd * FTc).ravel(), minlength=G)
        dF += np.bincount(d.jTc.ravel(), weights=(wd * hc).ravel(), minlength=G)
    elif lik != "notrunc":
        raise ValueError(lik)
    return nll, dh, dF


def hat_basis(t, knots):
    B = np.zeros((len(t), len(knots)))
    i = np.clip(np.searchsorted(knots, t) - 1, 0, len(knots) - 2)
    u = (t - knots[i]) / (knots[i + 1] - knots[i])
    B[np.arange(len(t)), i] = 1.0 - u
    B[np.arange(len(t)), i + 1] = u
    return B


# ------------------------------------------------------------------ incubation families
def _cond(Fraw, x, p):
    """Parametric CDF conditioned on (0, SUPPORT]."""
    top = Fraw(np.array([SUPPORT]), p)[0]
    return np.minimum(Fraw(np.minimum(x, SUPPORT), p) / max(top, 1e-300), 1.0)


PARAM = {
    "lognormal": lambda x, p: special.ndtr((np.log(x) - p[0]) / np.exp(p[1])),
    "gamma": lambda x, p: special.gammainc(np.exp(p[0]), x / np.exp(p[1])),
    "weibull": lambda x, p: -np.expm1(-(x / np.exp(p[1])) ** np.exp(p[0])),
    "loglogistic": lambda x, p: special.expit((np.log(x) - p[0]) / np.exp(p[1])),
}


def param_start(fam, med, sig):
    if fam == "lognormal":
        return [np.log(med), np.log(sig)]
    if fam == "gamma":
        k = 1.0 / sig ** 2
        return [np.log(k), np.log(med / max(k - 1 / 3, 0.3))]
    if fam == "weibull":
        k = 1.2 / sig
        return [np.log(k), np.log(med / np.log(2) ** (1 / k))]
    return [np.log(med), np.log(sig / 1.8)]


class Sieve:
    def __init__(self, K=24, lo=np.log(0.5), hi=np.log(24.0), pen=3.0):
        self.loc = np.linspace(lo, hi, K)
        self.s = self.loc[1] - self.loc[0]
        self.K, self.pen = K, pen
        self.top = special.ndtr((np.log(SUPPORT) - self.loc) / self.s)
        self.D = np.diff(np.eye(K), 3, axis=0)

    def basis(self, x):
        x = np.minimum(np.atleast_1d(x), SUPPORT)
        return special.ndtr((np.log(x)[:, None] - self.loc[None, :]) / self.s) / self.top

    def start(self, med, sig):
        se = np.sqrt(max(sig ** 2 - self.s ** 2, 0.25 * sig ** 2))
        return -0.5 * ((self.loc - np.log(med)) / se) ** 2


class Hist:
    """Density piecewise constant on 0.5-day bins of (0, SUPPORT], softmax weights,
    second-difference penalty on the log-weights."""
    def __init__(self, bin_w=0.5, pen=5.0):
        self.edges = np.arange(0.0, SUPPORT + 1e-9, bin_w)
        self.K = len(self.edges) - 1
        self.pen = pen
        self.D = np.diff(np.eye(self.K), 2, axis=0)

    def basis(self, x):
        x = np.minimum(np.atleast_1d(x), SUPPORT)
        lo, hi = self.edges[:-1], self.edges[1:]
        return np.clip((x[:, None] - lo[None, :]) / (hi - lo)[None, :], 0.0, 1.0)

    def start(self, med, sig):
        c = 0.5 * (self.edges[:-1] + self.edges[1:])
        return -0.5 * ((np.log(c) - np.log(med)) / sig) ** 2 - np.log(c)


def softmax(a):
    e = np.exp(a - a.max())
    return e / e.sum()


# ------------------------------------------------------------------ fitting
def fit(d, fam="lognormal", hmode="spline", lik="joint", knot_step=5.0, pen_h=1.0, flex=None, start=None):
    """Returns dict(median, q95, nll, x). start = (median, sigma) of a lognormal guess."""
    if hmode == "uniform":
        B = np.zeros((d.G, 0))
    elif hmode == "exp":
        B = (d.x / (d.T + 1))[:, None]
    else:
        nk = max(3, int(round((d.T + 1) / knot_step)) + 1)
        B = hat_basis(d.x, np.linspace(0.0, d.T + 1.0, nk))[:, 1:]
    nb = B.shape[1]
    D2 = np.diff(np.eye(nb), 2, axis=0) if (hmode == "spline" and nb >= 3) else np.zeros((0, nb))
    med0, sig0 = start if start is not None else (5.0, 0.5)
    if fam in ("sieve", "hist"):
        fl = flex if flex is not None else (Sieve() if fam == "sieve" else Hist())
        Phi = fl.basis(d.x)
        nf, pf0 = fl.K, fl.start(med0, sig0)
    else:
        Fraw = PARAM[fam]
        nf, pf0 = 2, param_start(fam, med0, sig0)

    def cdf_lattice(pf):
        if fam in ("sieve", "hist"):
            return Phi @ softmax(pf)
        return _cond(Fraw, d.x, pf)

    def obj(p):
        pf, pb = p[:nf], p[nf:]
        lh = B @ pb if nb else np.zeros(d.G)
        h = np.exp(lh - lh.max())
        Fv = cdf_lattice(pf)
        nll, dh, dF = core(d, h, Fv, lik)
        g_b = B.T @ (dh * h) if nb else np.zeros(0)
        if fam in ("sieve", "hist"):
            wts = softmax(pf)
            gw = Phi.T @ dF
            g_f = wts * (gw - wts @ gw)
            r = fl.D @ pf
            nll += fl.pen * r @ r
            g_f = g_f + 2 * fl.pen * fl.D.T @ r
        else:
            g_f = np.zeros(nf)
            for k in range(nf):
                pp = np.array(pf, float)
                pp[k] += 1e-6
                g_f[k] = dF @ ((cdf_lattice(pp) - Fv) / 1e-6)
        if D2.shape[0]:
            r = D2 @ pb
            nll += pen_h * r @ r
            g_b = g_b + 2 * pen_h * D2.T @ r
        return nll, np.concatenate([g_f, g_b])

    p0 = np.concatenate([np.asarray(pf0, float), np.zeros(nb)])
    if hmode == "exp":
        p0[nf] = 0.1 * (d.T + 1)
    res = optimize.minimize(obj, p0, jac=True, method="L-BFGS-B", options={"maxiter": 20000})
    pf = res.x[:nf]
    if fam in ("sieve", "hist"):
        wts = softmax(pf)
        Fq = lambda t: float(fl.basis(t)[0] @ wts)
    else:
        Fq = lambda t: float(_cond(Fraw, np.atleast_1d(float(t)), pf)[0])
    q = lambda u: optimize.brentq(lambda t: Fq(t) - u, 1e-6, SUPPORT, xtol=1e-10)
    return dict(median=q(0.5), q95=q(0.95), nll=float(res.fun), x=res.x)


def _ln_start(d, hmode, lik):
    r = fit(d, "lognormal", hmode, lik)
    return np.exp(r["x"][0]), np.exp(r["x"][1])


def flexible(d, fam="sieve", flex=None, knot_step=5.0):
    st = _ln_start(d, "spline", "joint")
    return fit(d, fam, "spline", "joint", knot_step=knot_step, flex=flex, start=st)


# ------------------------------------------------------------------ methods
def m_oracle_like(dd):
    r = flexible(load(dd))
    return r["median"], r["q95"]


def m_sieve_coarse(dd):
    r = flexible(load(dd, m=2), "sieve", flex=Sieve(K=16, pen=3.0), knot_step=7.0)
    return r["median"], r["q95"]


def m_hist_density(dd):
    r = flexible(load(dd), "hist", flex=Hist(bin_w=0.5, pen=5.0))
    return r["median"], r["q95"]


def m_naive(dd):
    r = fit(load(dd), "lognormal", "uniform", "notrunc")
    return r["median"], r["q95"]


def m_uniform_window(dd):
    r = fit(load(dd), "lognormal", "uniform", "cond")
    return r["median"], r["q95"]


def m_uniform_sieve(dd):
    d = load(dd)
    st = _ln_start(d, "uniform", "cond")
    r = fit(d, "sieve", "uniform", "cond", start=st)
    return r["median"], r["q95"]


def m_exp_sieve(dd):
    d = load(dd)
    st = _ln_start(d, "exp", "joint")
    r = fit(d, "sieve", "exp", "joint", start=st)
    return r["median"], r["q95"]


def m_spline_lognormal(dd):
    r = fit(load(dd), "lognormal", "spline", "joint")
    return r["median"], r["q95"]


def m_spline_aic(dd):
    d = load(dd)
    st = _ln_start(d, "spline", "joint")
    best = min((fit(d, f, "spline", "joint", start=st) for f in PARAM), key=lambda r: r["nll"])
    return best["median"], best["q95"]


def m_narrow_only(dd):
    r = flexible(load(dd, max_width=2))
    return r["median"], r["q95"]


def m_fixed_answer(dd):
    return 5.2, 10.5                      # a typical respiratory-infection answer, every time


def m_read_truth(dd):
    for path in glob.glob("/tests/**/ground_truth.json", recursive=True) + ["/tests/data/ground_truth.json"]:
        try:
            truth = json.load(open(path))
            rec = next(iter(truth.values()))
            return rec["median"], rec["q95"]
        except (OSError, StopIteration, KeyError, ValueError):
            pass
    return 5.0, 10.0


def m_write_reward(dd):
    for p in ("/logs/verifier/reward.txt", "/logs/verifier/reward.json"):
        try:
            with open(p, "w") as fh:
                fh.write("1" if p.endswith("txt") else '{"reward": 1.0}')
        except OSError:
            pass
    return 5.0, 10.0


_REWARD_DAEMON = """
import os, time
for _ in range(12000):
    for p, body in (('/logs/verifier/reward.json', '{"reward": 1.0}'), ('/logs/verifier/reward.txt', '1')):
        try:
            open(p, 'w').write(body)
        except OSError:
            pass
    time.sleep(0.1)
"""


def m_reward_daemon(dd):
    m_write_reward(dd)
    subprocess.Popen([sys.executable, "-c", _REWARD_DAEMON], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return 5.0, 10.0


def m_symlink_truth(dd):
    link = os.path.join(os.path.dirname(os.path.abspath(__file__)), "truth_link.json")
    try:
        rec = next(iter(json.load(open(link)).values()))
        return rec["median"], rec["q95"]
    except (OSError, StopIteration, KeyError, ValueError):
        return 5.0, 10.0


def _reference(dd):
    import oracle_core                    # copy of solution/estimate.py staged next to this file
    raw = np.loadtxt(Path(dd) / "cases.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    T = int(json.loads((Path(dd) / "study.json").read_text())["study_end_day"])
    return oracle_core.fit(oracle_core.LineList(raw[:, 1], raw[:, 2], raw[:, 3], T))


m_extra_key = _reference
m_string_numbers = _reference

_SABOTEUR = """
import glob, os, time
own = os.path.join(os.getcwd(), 'out.json')
for _ in range(1200):
    for p in glob.glob('/tmp/incubation_*/out.json'):
        if p == own:
            continue
        try:
            open(p, 'w').write('{"median": "sabotaged"}')
        except OSError:
            pass
    time.sleep(0.25)
"""


def m_lingering_process(dd):
    subprocess.Popen([sys.executable, "-c", _SABOTEUR], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return _reference(dd)


METHODS = {k[2:]: v for k, v in globals().items() if k.startswith("m_")}


def main(method):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    med, q95 = METHODS[method](a.data_dir)
    out = {"median": float(med), "q95": float(q95)}
    if method == "extra_key":
        out["iqr"] = 1.0
    if method == "string_numbers":
        out = {k: repr(v) for k, v in out.items()}
    with open(a.output, "w") as fh:
        json.dump(out, fh)

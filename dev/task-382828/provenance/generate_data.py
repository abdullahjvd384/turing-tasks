"""Generator for tully-fisher-malmquist-calibration (task #382828).

Every survey is simulated from a fixed seed, so the truth (the generating zero-point and slope of
the forward Tully-Fisher relation) is known by construction.

Model (per survey):
  space      galaxies are uniformly distributed in space (constant number density); true Hubble
             distance r = H0 d in km/s (H0 = 100 km/s/Mpc), distance modulus mu = 5 log10(r) + 15
  velocity   cz = r + v_pec, v_pec ~ N(0, sigma_v^2), independent of everything else
  width      eta = log10 W (inclination-corrected HI width, km/s) follows a modified-Schechter
             width function dn/deta ∝ 10^{(alpha+1)(eta-eta_star)} exp(-10^{beta(eta-eta_star)}),
             eta >= eta_lo (Papastergis et al. 2011 form)
  relation   M = a + b (eta - 2.5) + eps with E[eps | eta] = 0 (B band). The population is a hidden
             mixture of normal star-forming discs and an under-luminous population (bulge-dominated
             and low-surface-brightness discs; Rubin et al. 1985) that is Delta mag fainter at fixed
             eta. The under-luminous population is the majority (fraction fe_hi) except in two
             bands of line width, where normal discs take over (fraction fe_lo):
               f(eta) = fe_hi - (fe_hi - fe_lo) sum_k [L((eta - lo_k) / dip_w) - L((eta - hi_k) / dip_w)],
             L(x) = 1 / (1 + exp(-x)), for the bands (lo_k, hi_k) in `dips`. So the fraction does not
             change monotonically with line width. The bands start or end 0.03-0.04 dex from the
             graded line widths (2.35, 2.55, 2.75), which therefore sit on narrow plateaus.
             eps is (1 - f) Delta + N(0, sig^2) for the under-luminous population and
             -f Delta + N(0, sig^2) for the other, so the mean is exactly a + b (eta - 2.5) at every
             eta while the shape of the scatter changes with eta.
             sig(eta) = s_f + k w softplus((eta_b - eta) / w), w = 0.06: the scatter grows for slow
             rotators (Giovanelli et al. 1997)
  errors     logw = eta + N(0, logw_err^2), logw_err = sqrt(sx0^2 + (sx_i / tan i)^2) with the
             inclination i drawn isotropically in [45, 90] deg; mag = M + mu + N(0, mag_err^2),
             mag_err ~ U(0.03, 0.08)
  selection  the catalogue holds every galaxy with mag <= mag_limit and cz_min <= cz <= cz_max
             (complete); n_target galaxies are drawn from that selected population.

usage: python generate_data.py <task_dir> [--only dev|hidden]
Writes <task_dir>/environment/data/survey_k/{galaxies.csv,survey.json} (dev),
<task_dir>/tests/data/hidden_k/{hidden_galaxies.csv,hidden_survey.json} and
<task_dir>/tests/data/ground_truth.json (hidden), and dev truth next to this file.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

LN10 = np.log(10.0)

COMMON = dict(eta_lo=1.7, sm_lo=0.03, sm_hi=0.08)

DEV = {
    # development surveys: the same kind of structure as the hidden ones with a milder magnitude offset
    "survey_1": dict(seed=382828951, n=22000, a=-19.85, b=-7.00, eta_star=2.58, alpha=-0.75, beta=2.7,
                     s_f=0.30, k=0.9, eta_b=2.45, fe_lo=0.10, fe_hi=0.72, dips=((2.385, 2.515), (2.585, 2.715)),
                     dip_w=0.022, Delta=0.50,
                     mag_limit=15.5, cz_min=1000.0, cz_max=15000.0, sigma_v=160.0, sx0=0.015, sx_i=0.06),
    "survey_2": dict(seed=382828952, n=20000, a=-19.60, b=-7.50, eta_star=2.55, alpha=-1.05, beta=2.4,
                     s_f=0.32, k=0.7, eta_b=2.40, fe_lo=0.12, fe_hi=0.70, dips=((2.39, 2.515), (2.585, 2.71)),
                     dip_w=0.024, Delta=0.45,
                     mag_limit=15.8, cz_min=1200.0, cz_max=14000.0, sigma_v=195.0, sx0=0.012, sx_i=0.05),
    "survey_3": dict(seed=382828953, n=24000, a=-20.05, b=-6.50, eta_star=2.61, alpha=-0.55, beta=2.9,
                     s_f=0.27, k=1.2, eta_b=2.50, fe_lo=0.08, fe_hi=0.74, dips=((2.385, 2.52), (2.58, 2.715)),
                     dip_w=0.020, Delta=0.60,
                     mag_limit=15.2, cz_min=1000.0, cz_max=15000.0, sigma_v=160.0, sx0=0.018, sx_i=0.07),
}

HIDDEN = {
    # strong width dependence of the spread
    "hidden_1": dict(seed=382828851, n=24000, a=-19.75, b=-7.20, eta_star=2.59, alpha=-0.70, beta=2.8,
                     s_f=0.26, k=1.3, eta_b=2.50, fe_lo=0.08, fe_hi=0.70, dips=((2.385, 2.515), (2.585, 2.715)),
                     dip_w=0.020, Delta=1.15,
                     mag_limit=15.5, cz_min=1000.0, cz_max=15000.0, sigma_v=160.0, sx0=0.015, sx_i=0.06),
    # smoother band edges, mid-depth survey
    "hidden_2": dict(seed=382828852, n=22000, a=-19.95, b=-6.80, eta_star=2.57, alpha=-0.85, beta=2.6,
                     s_f=0.30, k=0.9, eta_b=2.45, fe_lo=0.10, fe_hi=0.72, dips=((2.39, 2.515), (2.585, 2.71)),
                     dip_w=0.022, Delta=1.10,
                     mag_limit=15.6, cz_min=1100.0, cz_max=15000.0, sigma_v=160.0, sx0=0.015, sx_i=0.06),
    # many slow rotators (steep low-width end), deep survey, sharpest band edges
    "hidden_3": dict(seed=382828853, n=24000, a=-19.60, b=-7.80, eta_star=2.54, alpha=-1.20, beta=2.3,
                     s_f=0.32, k=1.0, eta_b=2.40, fe_lo=0.06, fe_hi=0.68, dips=((2.385, 2.52), (2.58, 2.715)),
                     dip_w=0.018, Delta=1.25,
                     mag_limit=16.0, cz_min=1000.0, cz_max=13000.0, sigma_v=195.0, sx0=0.012, sx_i=0.05),
    # shallow survey, large line-width errors, smoother band edges
    "hidden_4": dict(seed=382828854, n=22000, a=-20.10, b=-6.40, eta_star=2.62, alpha=-0.60, beta=3.0,
                     s_f=0.28, k=1.2, eta_b=2.50, fe_lo=0.10, fe_hi=0.70, dips=((2.385, 2.515), (2.585, 2.715)),
                     dip_w=0.022, Delta=1.15,
                     mag_limit=15.0, cz_min=1000.0, cz_max=15000.0, sigma_v=160.0, sx0=0.02, sx_i=0.08),
    # steep relation, large peculiar velocities, highest plateau fraction
    "hidden_5": dict(seed=382828855, n=24000, a=-19.80, b=-8.00, eta_star=2.56, alpha=-0.95, beta=2.5,
                     s_f=0.33, k=0.8, eta_b=2.40, fe_lo=0.06, fe_hi=0.74, dips=((2.39, 2.52), (2.58, 2.71)),
                     dip_w=0.020, Delta=1.25,
                     mag_limit=15.7, cz_min=1200.0, cz_max=14000.0, sigma_v=200.0, sx0=0.015, sx_i=0.06),
    # shallow relation, smallest sample
    "hidden_6": dict(seed=382828856, n=20000, a=-19.70, b=-6.30, eta_star=2.60, alpha=-0.80, beta=2.7,
                     s_f=0.29, k=1.1, eta_b=2.55, fe_lo=0.08, fe_hi=0.70, dips=((2.385, 2.515), (2.585, 2.715)),
                     dip_w=0.020, Delta=1.10,
                     mag_limit=15.3, cz_min=1000.0, cz_max=15000.0, sigma_v=160.0, sx0=0.015, sx_i=0.07),
}


def width_logpdf(eta, S):
    t = eta - S["eta_star"]
    lp = (S["alpha"] + 1) * LN10 * t - 10.0 ** (S["beta"] * t)
    return np.where(eta >= S["eta_lo"], lp, -np.inf)


def sample_eta(rng, n, S):
    g = np.linspace(S["eta_lo"], 3.4, 16001)
    lp = width_logpdf(g, S)
    p = np.exp(lp - lp.max())
    c = np.cumsum(p); c /= c[-1]
    return np.interp(rng.random(n), c, g)


def scatter_sd(eta, S):
    w = 0.06
    return S["s_f"] + S["k"] * w * np.logaddexp(0.0, (S["eta_b"] - eta) / w)


def early_fraction(eta, S):
    """Fraction of the under-luminous population at true line width eta: fe_hi, falling to fe_lo
    inside each band (lo, hi) of S["dips"], with logistic edges of width dip_w."""
    f = np.full(np.shape(eta), S["fe_hi"], float)
    for lo, hi in S["dips"]:
        f = f - (S["fe_hi"] - S["fe_lo"]) * (1.0 / (1.0 + np.exp(-(eta - lo) / S["dip_w"]))
                                             - 1.0 / (1.0 + np.exp(-(eta - hi) / S["dip_w"])))
    return f


def draw_eps(rng, eta, S):
    fe = early_fraction(eta, S)
    early = rng.random(len(eta)) < fe
    mean = np.where(early, (1.0 - fe) * S["Delta"], -fe * S["Delta"])
    return mean + scatter_sd(eta, S) * rng.standard_normal(len(eta))


def simulate(S, n_target=None, seed=None):
    """Draw parent galaxies in batches until n_target pass the selection."""
    S = {**COMMON, **S}
    rng = np.random.default_rng(S["seed"] if seed is None else seed)
    n_target = S["n"] if n_target is None else n_target
    cmin, cmax, sv = S["cz_min"], S["cz_max"], S["sigma_v"]
    rlo, rhi = max(cmin - 6 * sv, 100.0), cmax + 6 * sv
    keep, got = [], 0
    while got < n_target:
        N = 200000
        r = (rlo ** 3 + rng.random(N) * (rhi ** 3 - rlo ** 3)) ** (1 / 3)
        cz = r + sv * rng.standard_normal(N)
        eta = sample_eta(rng, N, S)
        M = S["a"] + S["b"] * (eta - 2.5) + draw_eps(rng, eta, S)
        mu = 5 * np.log10(r) + 15
        cosi = rng.uniform(0.0, np.cos(np.radians(45.0)), N)          # isotropic, i in [45, 90] deg
        tani = np.sqrt(1 - cosi ** 2) / np.maximum(cosi, 1e-12)
        sx = np.sqrt(S["sx0"] ** 2 + (S["sx_i"] / tani) ** 2)
        sm = rng.uniform(S["sm_lo"], S["sm_hi"], N)
        x = eta + sx * rng.standard_normal(N)
        m = M + mu + sm * rng.standard_normal(N)
        sel = (m <= S["mag_limit"]) & (cz >= cmin) & (cz <= cmax)
        keep.append(dict(cz=cz[sel], mag=m[sel], mag_err=sm[sel], logw=x[sel], logw_err=sx[sel],
                         eta=eta[sel], r=r[sel]))
        got += int(sel.sum())
    return {k: np.concatenate([b[k] for b in keep])[:n_target] for k in keep[0]}


QUANTILE_ETAS = (2.35, 2.55, 2.75)  # true line widths at which the scatter quantiles are graded
QUANTILE_PROBS = (0.10, 0.90)


def scatter_quantiles(S):
    """Exact 10th and 90th percentiles of eps = M - (a + b (eta - 2.5)) at each eta in
    QUANTILE_ETAS: the zero-mean two-population normal mixture inverted by bisection."""
    S = {**COMMON, **S}
    out = []
    for e in QUANTILE_ETAS:
        fe = float(early_fraction(np.array([e]), S)[0])
        sd = float(scatter_sd(np.array([e]), S)[0])
        mus = (-fe * S["Delta"], (1.0 - fe) * S["Delta"])
        ws = (1.0 - fe, fe)

        def cdf(x):
            return sum(w * 0.5 * math.erfc(-(x - m) / (sd * math.sqrt(2.0))) for w, m in zip(ws, mus))
        row = []
        for p in QUANTILE_PROBS:
            lo, hi = -20.0, 20.0
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                if cdf(mid) < p:
                    lo = mid
                else:
                    hi = mid
            row.append(round(0.5 * (lo + hi), 6))
        out.append(row)
    return out


def survey_meta(S):
    return {"mag_limit": S["mag_limit"], "cz_min": S["cz_min"], "cz_max": S["cz_max"], "sigma_v": S["sigma_v"]}


def write_csv(path, g):
    lines = ["galaxy,cz,mag,mag_err,logw,logw_err"]
    for i in range(len(g["cz"])):
        lines.append(f"{i + 1},{g['cz'][i]:.1f},{g['mag'][i]:.3f},{g['mag_err'][i]:.3f},"
                     f"{g['logw'][i]:.4f},{g['logw_err'][i]:.4f}")
    path.write_bytes(("\n".join(lines) + "\n").encode())


def main(task_dir, only=None):
    task_dir = Path(task_dir)
    here = Path(__file__).resolve().parent
    if only in (None, "dev"):
        truth = {}
        for name, S in DEV.items():
            g = simulate(S)
            out = task_dir / "environment" / "data" / name
            out.mkdir(parents=True, exist_ok=True)
            write_csv(out / "galaxies.csv", g)
            (out / "survey.json").write_bytes((json.dumps(survey_meta(S), indent=2) + "\n").encode())
            truth[name] = {"zero_point": S["a"], "slope": S["b"], "scatter_quantiles": scatter_quantiles(S),
                           "n": len(g["cz"])}
        (here / "dev_truth.json").write_bytes((json.dumps(truth, indent=2) + "\n").encode())
    if only in (None, "hidden"):
        truth = {}
        for name, S in HIDDEN.items():
            g = simulate(S)
            out = task_dir / "tests" / "data" / name
            out.mkdir(parents=True, exist_ok=True)
            write_csv(out / "hidden_galaxies.csv", g)
            (out / "hidden_survey.json").write_bytes((json.dumps(survey_meta(S), indent=2) + "\n").encode())
            truth[name] = {"zero_point": S["a"], "slope": S["b"], "scatter_quantiles": scatter_quantiles(S)}
        (task_dir / "tests" / "data" / "ground_truth.json").write_bytes((json.dumps(truth, indent=2) + "\n").encode())


if __name__ == "__main__":
    only = None
    if "--only" in sys.argv:
        only = sys.argv[sys.argv.index("--only") + 1]
    main(sys.argv[1], only)

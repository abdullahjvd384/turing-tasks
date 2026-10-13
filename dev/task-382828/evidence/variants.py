"""Estimator variants for calibration and controls (task #382828, v6).

All variants share the reference likelihood engine (solution/estimate.py) and differ only in the
modelling choices for the parts the task leaves open or that are easy to get wrong:
  scatter shape   'mix'       zero-mean two-component mixture whose fraction is a free function of
                              line width: logit piecewise linear on 17 knots 0.05 dex apart (reference)
                  'mix_alt'   same fraction knots, a separate scale for component 2, 4 spread knots
                              and 9 width-function knots (positive variant)
                  'mix_res006' same with 14 knots 0.06 dex apart (2.07, 2.13, ...): coarser than the
                              plateaus around the graded widths
                  'mix_res010' same with 10 knots 0.10 dex apart: as wide as the bands it must resolve
                  'mix_graded' same with knots at the graded line widths only (2.3, 2.55, 2.8)
                  'mix_coarse' same with 4 knots 0.25 dex apart (the v4 reference): too coarse to
                              follow a fraction that falls and rises again
                  'mix_linear' same with a logit linear in line width (2 knots): the fraction can
                              only rise or only fall
                  'mix_const' same with a fraction that does not depend on the width (a skewed
                              scatter of constant shape)
                  'fixed'     one normal component (fixed shape; v1 reference)
  scatter spread  'flex' (log sigma piecewise linear, 5 knots), 'flex4', 'loglin', 'const'
  width function  'flex' (log density piecewise linear, 12 knots), 'flex9', 'gauss' (normal)
  distances       'malmquist' (p(r|cz) proportional to r^2 N(cz; r, sigma_v^2)), 'symmetric'
                  (mu ~ N(mu(cz), (5/ln10 sigma_v/cz)^2), no volume prior), 'exact' (mu = mu(cz))
  quantiles       'model' (from the fitted scatter distribution), 'observed' (raw percentiles of
                  the observed residuals near each width: ignores truncation and both errors)

Every variant returns the zero-point, the slope and the scatter quantiles (10th and 90th
percentiles of M - (a + b (eta - 2.5)) at eta = 2.35, 2.55 and 2.75).
"""
import math
import sys
from pathlib import Path

import numpy as np

try:                                    # staged next to a copy of the reference (controls)
    import oracle_core as E  # noqa: E402
except ImportError:                     # in the repository
    ROOT = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(ROOT / "tasks" / "task-382828" / "solution"))
    import estimate as E  # noqa: E402

FRAC = {"mix": E.FRAC_KNOTS, "mix_alt": E.FRAC_KNOTS, "mix_res006": tuple(round(2.07 + 0.06 * k, 2) for k in range(14)),
        "mix_res010": tuple(round(2.0 + 0.1 * k, 2) for k in range(10)), "mix_graded": (2.3, 2.55, 2.8),
        "mix_coarse": (2.1, 2.35, 2.6, 2.85), "mix_linear": (2.1, 2.85), "mix_const": (2.5,), "fixed": None,
        "mix_f04": tuple(round(2.05 + 0.04 * k, 2) for k in range(21)),
        "mix_f03": tuple(round(2.05 + 0.03 * k, 2) for k in range(27)),
        "mix_f025": tuple(round(2.05 + 0.025 * k, 3) for k in range(33))}
PROTO = {k: dict(shape=k, scat="flex", prior="flex", dist="malmquist") for k in ("mix_f04", "mix_f03", "mix_f025")}

VARIANTS = {
    "reference":       dict(shape="mix", scat="flex", prior="flex", dist="malmquist"),
    "mix_alt":         dict(shape="mix_alt", scat="flex4", prior="flex9", dist="malmquist"),
    "mix_cz_exact":    dict(shape="mix", scat="flex", prior="flex", dist="exact"),
    "mix_res006":      dict(shape="mix_res006", scat="flex", prior="flex", dist="malmquist"),
    "mix_res010":      dict(shape="mix_res010", scat="flex", prior="flex", dist="malmquist"),
    "mix_graded":      dict(shape="mix_graded", scat="flex", prior="flex", dist="malmquist"),
    "mix_coarse":      dict(shape="mix_coarse", scat="flex", prior="flex", dist="malmquist"),
    "mix_linear":      dict(shape="mix_linear", scat="flex", prior="flex", dist="malmquist"),
    "const_mix":       dict(shape="mix_const", scat="flex", prior="flex", dist="malmquist"),
    "fixed_shape":     dict(shape="fixed", scat="flex", prior="flex", dist="malmquist"),
    "const_scatter":   dict(shape="fixed", scat="const", prior="flex", dist="malmquist"),
    "fixed_cz_exact":  dict(shape="fixed", scat="flex", prior="flex", dist="exact"),
    "typical_careful": dict(shape="fixed", scat="loglin", prior="gauss", dist="symmetric"),
    "linear_careless": dict(shape="mix_linear", scat="loglin", prior="gauss", dist="symmetric"),
    "observed_quantiles": dict(shape="mix", scat="flex", prior="flex", dist="malmquist", quantiles="observed"),
}
# Every combination of the modelling choices that omit the crux, a scatter shape that changes
# back and forth along the line-width axis (54 estimators): one normal, a constant-fraction mixture
# or a mixture whose fraction is monotonic (linear logit), each with every spread, width function
# and distance treatment. Used to check that no crux-free model, and no combination of other mistakes
# with it, passes.
GRID = {f"cf_{sh}_{sc}_{pr}_{di}": dict(shape=sh, scat=sc, prior=pr, dist=di)
        for sh in ("fixed", "mix_const", "mix_linear") for sc in ("flex", "loglin", "const")
        for pr in ("flex", "gauss") for di in ("malmquist", "symmetric", "exact")}
# Variants that resolve the change of the scatter shape along the whole line-width axis (the crux).
WITH_CRUX = ("reference", "mix_alt", "mix_cz_exact")
POSITIVE = ("reference", "mix_alt")
Z90 = 1.2815515655446004            # 90th percentile of the standard normal
OBS_HALF_WIDTH = 0.05               # dex; window in measured logw for the observed percentiles


def nodes(cz, sigma_v, dist):
    if dist == "malmquist":
        return E.distance_nodes(cz, sigma_v)
    n = len(cz)
    off = np.arange(n + 1, dtype=np.int64)
    mu = 5 * np.log10(cz) + 15
    var = ((5 / math.log(10)) * sigma_v / cz) ** 2 if dist == "symmetric" else np.zeros(n)
    return off, mu, np.zeros(n), np.asarray(var, float)


class Variant(E.TFModel):
    def __init__(self, gal, meta, shape="mix", scat="flex", prior="flex", dist="malmquist"):
        frac = FRAC[shape]
        sk = (2.05, 2.35, 2.65, 2.95) if scat == "flex4" else E.SCAT_KNOTS
        npk = 9 if prior == "flex9" else E.N_PRIOR_KNOTS
        super().__init__(gal, meta, scat_knots=sk, frac_knots=frac, n_prior_knots=npk,
                         sep_scale=(shape == "mix_alt"),
                         nodes=nodes(gal["cz"].to_numpy(float), float(meta["sigma_v"]), dist))
        if prior == "gauss":
            g = (self.G - 2.5) / 0.3
            self.B = np.stack([g, -0.5 * g * g], 1); self.nk = 2
        if scat == "loglin":
            self.S = np.stack([np.ones_like(self.G), self.G - 2.5], 1); self.ns = 2
        elif scat == "const":
            self.S = np.ones((len(self.G), 1)); self.ns = 1
        self.prior, self.scat = prior, scat

    def base_start(self, a0, b0):
        if self.prior == "gauss":
            g = (self.x.mean() - 2.5) / 0.3; s2 = (self.x.std() / 0.3) ** 2
            th = np.array([g / s2, 1.0 / s2])
        else:
            mx, sd = self.x.mean(), self.x.std()
            kc = (self.B * self.G[:, None]).sum(0) / self.B.sum(0)
            th = -0.5 * ((kc - mx) / (1.5 * sd)) ** 2
        c = np.full(self.ns, math.log(0.4))
        if self.scat == "loglin":
            c[1:] = 0.0
        return np.concatenate([[a0, b0], c, th])

    def bounds(self):
        bd = E.TFModel.bounds(self)
        if self.scat == "loglin":
            bd[3] = (-10.0, 10.0)
        if self.prior == "gauss":
            k = 2 + self.ns
            bd[k:k + 2] = [(-60.0, 60.0), (1e-3, 1e4)]
        return bd


def model_quantiles(model, p):
    """Scatter quantiles implied by a fitted model (one row per graded eta; columns 10th, 90th
    percentile)."""
    if model.F is not None:
        return E.scatter_quantiles(model, p)
    c = model.split(p)[2]
    out = []
    for e in E.QUANTILE_ETAS:
        sig = math.exp(float(np.interp(e, model.G, model.S @ c)))
        out.append([-Z90 * sig, Z90 * sig])
    return out


def observed_quantiles(gal, a, b):
    """Naive scatter quantiles: percentiles of the observed residuals mag - mu(cz) - (a + b (logw -
    2.5)) of the catalogue galaxies whose measured logw lies within OBS_HALF_WIDTH of each eta.
    Ignores the flux limit and the errors in both variables."""
    x = gal["logw"].to_numpy(float)
    res = gal["mag"].to_numpy(float) - (5 * np.log10(gal["cz"].to_numpy(float)) + 15) - (a + b * (x - 2.5))
    out = []
    for e in E.QUANTILE_ETAS:
        r = res[np.abs(x - e) <= OBS_HALF_WIDTH]
        out.append([float(np.percentile(r, 100 * q)) for q in E.QUANTILE_PROBS])
    return out


_STAGE1 = {}                            # one-component fits of the current dataset, by (scat, prior, dist)


def fit_variant(gal, meta, name):
    """Returns (zero_point, slope, scatter_quantiles, iterations, optimiser message)."""
    spec = dict(VARIANTS[name] if name in VARIANTS else GRID[name] if name in GRID else PROTO[name])
    qmode = spec.pop("quantiles", "model")
    key = (id(gal), spec["scat"], spec["prior"], spec["dist"])
    if key not in _STAGE1:
        if any(k[0] != id(gal) for k in _STAGE1):
            _STAGE1.clear()
        a0, b0 = E.quick_start(gal, meta)
        one = Variant(gal, meta, **{**spec, "shape": "fixed"})
        _STAGE1[key] = (a0, b0, one, one.fit(one.base_start(a0, b0)))
    a0, b0, one, r1 = _STAGE1[key]
    if spec["shape"] == "fixed":
        model, best = one, r1
    else:
        model = Variant(gal, meta, **spec)
        best = None
        for p0 in E.mixture_starts(model, a0, b0, r1.x):
            r = model.fit(p0)
            if best is None or r.fun < best.fun:
                best = r
    a, b = float(best.x[0]), float(best.x[1])
    q = observed_quantiles(gal, a, b) if qmode == "observed" else model_quantiles(model, best.x)
    return a, b, q, int(best.nit), str(best.message)

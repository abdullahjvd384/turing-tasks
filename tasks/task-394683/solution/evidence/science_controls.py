"""Science controls of task 394683, computed once outside the verifier (their outputs are stored in answers.json by
make_answers.py and replayed in the verifier image by controls.py; docs/EVIDENCE_BUDGET.md rule 2).

python3 science_controls.py <method> --data-dir <DIR> --output <FILE>

Each method is a natural but incomplete treatment of the arrival-time data; every one ignores that the velocity
switches in time, which is the crux of the task:
  ade_fit            one advection-diffusion law (drift v, dispersion D) fitted by maximum likelihood to all three
                     segment times jointly (inverse-Gaussian first-passage densities); quantiles at the query
                     distance from the fitted inverse-Gaussian law
  static_mixture     static heterogeneity: three velocity classes with fixed weights (each particle keeps its class
                     for ever, no switching), one dispersion D, fitted by maximum likelihood to the joint law of the
                     three segment times; quantiles at the query distance from the fitted mixture of inverse-Gaussian
                     laws
  scale_dependent    per-detector inverse-Gaussian fits (the mean velocity from the overall mean transit, an apparent
                     dispersion D(L) per detector); D(L) is extrapolated to the query distance by a power law through
                     the three detectors (the "scale-dependent dispersion" ansatz) and the inverse-Gaussian quantiles
                     are returned
  ballistic_scaling  the empirical quantiles of the arrival time at the farthest detector, scaled by the ratio of the
                     query distance to that detector's distance (frozen-velocity extrapolation)
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.stats import invgauss

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
LEVELS = np.array([0.1, 0.5, 0.9])


def ig_logpdf(t, L, v, D):
    """Log density of the first-passage time of Brownian motion with drift v and diffusivity D over distance L:
    inverse Gaussian with mean L/v and shape L^2/(2D) (scipy: mu = mean/scale, scale = L^2/(2D))."""
    scale = L * L / (2.0 * D)
    mu = (L / v) / scale
    return invgauss.logpdf(t, mu, scale=scale)


def ig_ppf(p, L, v, D):
    scale = L * L / (2.0 * D)
    return invgauss.ppf(p, (L / v) / scale, scale=scale)


def load(d):
    query = json.load(open(os.path.join(d, "query.json")))
    dets = np.array(query["detector_distances"], float)
    arr = np.loadtxt(os.path.join(d, "arrivals.csv"), delimiter=",", skiprows=1)
    times = arr[:, 1:4]
    taus = np.column_stack([times[:, 0], times[:, 1] - times[:, 0], times[:, 2] - times[:, 1]])
    segs = np.diff(np.concatenate([[0.0], dets]))
    return dets, float(query["query_distance"]), times, taus, segs


def m_ade_fit(d):
    dets, Lq, times, taus, segs = load(d)
    vbar = segs.sum() / taus.sum(axis=1).mean()

    def nll(th):
        v, D = np.exp(th)
        return -sum(ig_logpdf(taus[:, j], segs[j], v, D).sum() for j in range(3))
    res = minimize(nll, np.log([vbar, 0.05]), method="Nelder-Mead", options={"xatol": 1e-8, "fatol": 1e-8})
    v, D = np.exp(res.x)
    q = ig_ppf(LEVELS, Lq, v, D)
    return q, {"v": v, "D": D}


def m_static_mixture(d):
    dets, Lq, times, taus, segs = load(d)
    vbar = segs.sum() / taus.sum(axis=1).mean()

    def unpack(th):
        v = np.exp(th[:3])
        w = np.exp(th[3:6])
        w = w / w.sum()
        return v, w, float(np.exp(th[6]))

    def nll(th):
        v, w, D = unpack(th)
        logp = np.zeros((taus.shape[0], 3))
        for k in range(3):
            logp[:, k] = np.log(w[k]) + sum(ig_logpdf(taus[:, j], segs[j], v[k], D) for j in range(3))
        m = logp.max(axis=1)
        return -(m + np.log(np.exp(logp - m[:, None]).sum(axis=1))).sum()
    th0 = np.concatenate([np.log(vbar * np.array([1.6, 1.0, 0.5])), np.log([1 / 3] * 3), [np.log(0.02)]])
    res = minimize(nll, th0, method="Nelder-Mead", options={"maxfev": 6000, "xatol": 1e-7, "fatol": 1e-7, "adaptive": True})
    res = minimize(nll, res.x, method="L-BFGS-B")
    v, w, D = unpack(res.x)
    # quantiles of the mixture at Lq by bisection on the mixture CDF
    scale = Lq * Lq / (2.0 * D)

    def cdf(t):
        return sum(w[k] * invgauss.cdf(t, (Lq / v[k]) / scale, scale=scale) for k in range(3))
    q = []
    for p in LEVELS:
        lo, hi = 1e-6, 1e4
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if cdf(mid) < p:
                lo = mid
            else:
                hi = mid
        q.append(0.5 * (lo + hi))
    return np.array(q), {"v": v.tolist(), "w": w.tolist(), "D": D}


def m_scale_dependent(d):
    dets, Lq, times, taus, segs = load(d)
    vbar = dets[2] / times[:, 2].mean()
    Ds = []
    for j in range(3):
        res = minimize(lambda th: -ig_logpdf(times[:, j], dets[j], vbar, np.exp(th[0])).sum(), [np.log(0.05)],
                       method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-9})
        Ds.append(float(np.exp(res.x[0])))
    Ds = np.array(Ds)
    slope, dataset = np.polyfit(np.log(dets), np.log(Ds), 1)
    Dq = float(np.exp(dataset + slope * np.log(Lq)))
    return ig_ppf(LEVELS, Lq, vbar, Dq), {"v": vbar, "D_per_detector": Ds.tolist(), "exponent": slope, "D_query": Dq}


def m_ballistic_scaling(d):
    dets, Lq, times, taus, segs = load(d)
    q = np.quantile(times[:, 2], LEVELS) * (Lq / dets[2])
    return q, {}


METHODS = {k[2:]: v for k, v in list(globals().items()) if k.startswith("m_")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("method")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    q, info = METHODS[a.method](a.data_dir)
    q = np.maximum.accumulate(np.maximum(np.asarray(q, float), 1e-9))   # keep the output contract (increasing)
    if not (q[0] < q[1] < q[2]):
        q = np.array([q[0], q[0] * 1.000001, q[0] * 1.000002])
    print(json.dumps({"method": a.method, "quantiles": q.tolist(), "info": info}), file=sys.stderr)
    with open(a.output, "w") as fh:
        json.dump({"t10": float(q[0]), "t50": float(q[1]), "t90": float(q[2])}, fh)


if __name__ == "__main__":
    main()

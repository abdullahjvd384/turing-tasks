"""Finite-sample identifiability of the day effects on the real hidden claim files (Task Clarity,
post-eval auto review of #392871, 2026-10-19).

The reviewer's counterexample (from Opus's trajectory, on Opus's own simulated claim file): fixing the
check-in / check-out relative risks at the truth (1.32, 0.24) or at another permitted pair (0.10, 0.80)
changed the penalised NLL by only 2 while the median moved by 0.78 days.

This script answers the question on the files that are actually graded. For every hidden claim file and
every (check-in factor, check-out factor) pair on a grid that the stated floor allows (all of c_in,
c_out, c_in * c_out and 1 within a factor 20 of the largest), it fixes the two factors, refits everything
else with the reference model (exposure-intensity curve and lognormal-mixture latency sieve, same penalties,
warm-started from the reference's own fit) and records the profile objective and the two quantiles. The
profile likelihood region {pairs : objective - minimum <= 3.0} is the 95% region for two parameters
(chi-square 5.99 / 2); 4.6 is the 99% region. If every pair in the region gives quantiles within the
tolerances, the graded files separate the day effects from the latency location. profile_mle.py adds the
free maximum-likelihood pair (the regions are measured from it), profile_ridge_h6.py the hidden_6 ridge between
grid pairs, and profile_summary.py lists every region.

usage: python3 profile_day_effects.py <hidden_k> [...]    (writes logs/profile_<hidden_k>.jsonl)
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import optimize

HERE = Path(__file__).resolve().parent
# the task folder: tasks/task-392871 in the author's repository, two levels up in the uploaded solution/evidence/
TASK = HERE.parents[1] if (HERE.parents[1] / "tests" / "data").exists() else HERE.parents[2] / "tasks" / "task-392871"
sys.path.insert(0, str(TASK / "solution"))
import estimate as E  # noqa: E402

DATA = TASK / "tests" / "data"
GT = json.loads((DATA / "ground_truth.json").read_text())
TRUE_FACTORS = {"hidden_1": (1.0, 7.0), "hidden_2": (0.45, 5.5), "hidden_3": (4.0, 2.0),
                "hidden_4": (7.0, 1.0), "hidden_5": (5.0, 0.5), "hidden_6": (1.0, 1.0)}
LEVELS = [2.0 ** k for k in range(-4, 5)]          # 1/16 .. 16, factor-2 spacing
EXTRA = [(0.10, 0.80)]                              # the reviewer's alternative pair


def allowed(ci, co):
    v = [1.0, ci, co, ci * co]                      # day values in the stay, one-day stays multiply
    return min(v) / max(v) >= 1 / 20 - 1e-12


def load(name):
    raw = np.loadtxt(DATA / name / "hidden_claims.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    st = json.loads((DATA / name / "hidden_portal.json").read_text())
    S, T, TB = int(st["portal_start_day"]), int(st["export_day"]), int(st["last_checkout_day"])
    d = E.ClaimList(raw[:, 1], raw[:, 2], raw[:, 3], T, E.delay_pmf(raw[:, 3], raw[:, 4], S, T), S)
    return d, TB


def fixed_fit(d, TB, theta, start):
    """Reference sieve fit of the curve and the latency with log factors theta (check-in, check-out) fixed.
    Returns (penalised objective, unpenalised nll, median, q95, x)."""
    pos = d.pos_all[[0, 2]]
    top_t = float(min(TB, d.T) + 1)
    nk = max(3, int(round(top_t / E.KNOT_STEP)) + 1)
    B = E.hat_basis(np.minimum(d.x, top_t), np.linspace(0.0, top_t, nk))[:, 1:]
    nb = B.shape[1]
    D2 = np.diff(np.eye(nb), 2, axis=0)
    loc = np.linspace(E.SIEVE_LO, E.SIEVE_HI, E.SIEVE_K)
    s = loc[1] - loc[0]
    top = E.special.ndtr((np.log(E.SUPPORT) - loc) / s)

    def basis(t):
        t = np.minimum(np.atleast_1d(t), E.SUPPORT)
        return E.special.ndtr((np.log(t)[:, None] - loc[None, :]) / s) / top[None, :]

    Phi = basis(d.x)
    D3 = np.diff(np.eye(E.SIEVE_K), 3, axis=0)
    th = np.asarray(theta, float)

    def parts(p):
        a, beta = p[:E.SIEVE_K], p[E.SIEVE_K:]
        e = np.exp(a - a.max()); wts = e / e.sum()
        lh = B @ beta; h = np.exp(lh - lh.max())
        nll, dh, dF, _ = E.neg_loglik(d, h, Phi @ wts, th, pos)
        return a, beta, wts, h, nll, dh, dF

    def obj(p):
        a, beta, wts, h, nll, dh, dF = parts(p)
        r, r2 = D3 @ a, D2 @ beta
        gw = Phi.T @ dF
        g_a = wts * (gw - wts @ gw) + 2.0 * E.PEN_F * D3.T @ r
        g_b = B.T @ (dh * h) + 2.0 * E.PEN_H * D2.T @ r2
        return nll + E.PEN_F * r @ r + E.PEN_H * r2 @ r2, np.concatenate([g_a, g_b])

    res = optimize.minimize(obj, start, jac=True, method="L-BFGS-B", options={"maxiter": 20000})
    a, beta, wts, h, nll, *_ = parts(res.x)

    def q(p):
        return optimize.brentq(lambda t: float(basis(t)[0] @ wts) - p, 1e-6, E.SUPPORT, xtol=1e-10)

    return float(res.fun), float(nll), q(0.5), q(0.95), res.x


def run(name):
    d, TB = load(name)
    _, _, _, st = E.fit_structure(d, TB, (0, 2))
    _, _, _, st0 = E.fit_structure(d, TB, ())
    start = np.concatenate([st["a"], st["beta"]])
    truth = GT[name]
    pairs = [(ci, co) for ci in LEVELS for co in LEVELS if allowed(ci, co)]
    pairs += [TRUE_FACTORS[name]] + EXTRA
    (HERE / "logs").mkdir(exist_ok=True)
    out = HERE / "logs" / f"profile_{name}.jsonl"
    with open(out, "w") as fh:
        for ci, co in pairs:
            pen, nll, med, q95, _ = fixed_fit(d, TB, (np.log(ci), np.log(co)), start)
            rec = {"file": name, "c_in": ci, "c_out": co, "pen_obj": pen, "nll": nll,
                   "median": med, "q95": q95, "err_median": med - truth["median"], "err_q95": q95 - truth["q95"]}
            fh.write(json.dumps(rec) + "\n"); fh.flush()
            print(f"{name} ({ci:7.4f},{co:7.4f}) obj {pen:12.3f} med {med - truth['median']:+.3f} "
                  f"q95 {q95 - truth['q95']:+.3f}", flush=True)


if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool(min(3, len(sys.argv) - 1)) as pool:
        pool.map(run, sys.argv[1:])

"""Finite-sample identifiability of the scored quantities on the real hidden files (profile likelihood of each
quantile; rule in CLAUDE.md, "Finite-sample identifiability of every hidden file").

For every hidden file and each scored quantile (median, 95th percentile) the reference model is refitted with that
quantile pinned at truth - tolerance and at truth + tolerance; everything else (exposure intensity, every free
relative-risk factor of the stated class, the latency sieve) is maximised. The profile objective at the pin is
compared with the free maximum. The file determines the quantity within the tolerance if both boundary points are
at least 3.0 log-likelihood units worse than the best fit (the 2-df 95% threshold; the 1-df threshold for a single
quantity is 1.92). Reported: unpenalised negative log-likelihood differences and penalised-objective differences.

usage: python profile_quantiles.py <task_dir> <tol_median> <tol_q95> [hidden_k ...]
       (writes <task_dir>/../../dev/<task>/evidence/logs/profile_quantiles.log when run from the repository, or
        profile_quantiles.log next to this file)"""
import importlib.util
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from scipy import optimize

PIN = 1.0e6                  # weight of the quantile pin (F(m) - q)^2: the pinned CDF value is exact to ~1e-4


def reference(task):
    spec = importlib.util.spec_from_file_location("reference_estimator", Path(task) / "solution" / "estimate.py")
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    return R


def fit_all(R, d, TB, start_state, pin=None):
    """Sieve stage of the reference with every relative-risk factor of the class free (rows = all positions),
    optionally with the CDF pinned: pin = (m, q). Returns (penalised objective, unpenalised nll, CDF at m)."""
    rows = tuple(range(d.pos_all.shape[0]))
    pos = d.pos_all[list(rows)]
    top_t = float(min(TB, d.T) + 1)
    nk = max(3, int(round(top_t / R.KNOT_STEP)) + 1)
    B = R.hat_basis(np.minimum(d.x, top_t), np.linspace(0.0, top_t, nk))[:, 1:]
    nb = B.shape[1]
    D2 = np.diff(np.eye(nb), 2, axis=0)
    loc = np.linspace(R.SIEVE_LO, R.SIEVE_HI, R.SIEVE_K)
    s = loc[1] - loc[0]
    top = R.special.ndtr((np.log(R.SUPPORT) - loc) / s)

    def basis(t):
        t = np.minimum(np.atleast_1d(t), R.SUPPORT)
        return R.special.ndtr((np.log(t)[:, None] - loc[None, :]) / s) / top[None, :]

    Phi = basis(d.x)
    D3 = np.diff(np.eye(R.SIEVE_K), 3, axis=0)
    phi_m = basis(pin[0])[0] if pin else None

    def obj(p, with_pin=True):
        a, beta, theta = p[:R.SIEVE_K], p[R.SIEVE_K:R.SIEVE_K + nb], p[R.SIEVE_K + nb:]
        e = np.exp(a - a.max()); wts = e / e.sum()
        lh = B @ beta; h = np.exp(lh - lh.max())
        nll, dh, dF, dth = R.neg_loglik(d, h, Phi @ wts, theta, pos)
        r3, r2 = D3 @ a, D2 @ beta
        gw = Phi.T @ dF
        g_a = wts * (gw - wts @ gw) + 2.0 * R.PEN_F * D3.T @ r3
        g_b = B.T @ (dh * h) + 2.0 * R.PEN_H * D2.T @ r2
        g_t = dth + 2.0 * R.PEN_K * theta
        pen = nll + R.PEN_F * r3 @ r3 + R.PEN_H * r2 @ r2 + R.PEN_K * theta @ theta
        if pin and with_pin:
            c = phi_m @ wts - pin[1]
            pen += PIN * c * c
            g_a = g_a + 2.0 * PIN * c * wts * (phi_m - wts @ phi_m)
        return pen, np.concatenate([g_a, g_b, g_t]), nll, wts

    x0 = np.concatenate([start_state["a"], start_state["beta"],
                         [start_state["theta"].get(r, 0.0) for r in rows]])
    res = optimize.minimize(lambda p: obj(p)[:2], x0, jac=True, method="L-BFGS-B", options={"maxiter": 20000})
    pen, _, nll, wts = obj(res.x, with_pin=False)
    return pen, nll, (float(phi_m @ wts) if pin else None), res.x


def one(job):
    task, name, tol_m, tol_q, data_names = job
    R = reference(task)
    d, TB = R.load_data(Path(task) / "tests" / "data" / name, prefix="hidden_")
    truth = json.loads((Path(task) / "tests" / "data" / "ground_truth.json").read_text())[name]
    rows = tuple(range(d.pos_all.shape[0]))
    r0 = R.fit_structure(d, TB, ())
    rf = R.fit_structure(d, TB, rows, init=r0[3])
    free_pen, free_nll, _, _ = fit_all(R, d, TB, rf[3])
    out = [f"{name}: free fit median {rf[1] - truth['median']:+.3f}, q95 {rf[2] - truth['q95']:+.3f}"]
    worst = np.inf
    for q, key, tol in ((0.5, "median", tol_m), (0.95, "q95", tol_q)):
        for sign in (-1, 1):
            m = truth[key] + sign * tol
            pen, nll, F_m, _ = fit_all(R, d, TB, rf[3], pin=(m, q))
            dn, dp = nll - free_nll, pen - free_pen
            worst = min(worst, dn, dp)
            out.append(f"   {key} pinned at truth {sign * tol:+.2f} = {m:.3f} (CDF there {F_m:.4f}): "
                       f"nll +{dn:.2f}, penalised +{dp:.2f}  {'ok' if min(dn, dp) >= 3.0 else 'TOO CLOSE'}")
    return name, worst, "\n".join(out)


if __name__ == "__main__":
    task = Path(sys.argv[1]).resolve()
    tol_m, tol_q = float(sys.argv[2]), float(sys.argv[3])
    names = sys.argv[4:] or sorted(json.loads((task / "tests" / "data" / "ground_truth.json").read_text()))
    jobs = [(str(task), n, tol_m, tol_q, None) for n in names]
    lines, ok = [], True
    with Pool(min(3, len(jobs))) as pool:
        for name, worst, text in pool.imap(one, jobs):
            print(text, flush=True)
            lines.append(text)
            ok &= worst >= 3.0
    summary = ("ALL FILES PASS: every boundary point (truth +- tolerance) is at least 3.0 units worse than the best fit"
               if ok else "SOME FILES FAIL: a boundary point is within 3.0 units of the best fit")
    print(summary)
    head = (f"Profile likelihood of the scored quantiles on the hidden files of {task.name} (tolerances: median "
            f"{tol_m}, 95th percentile {tol_q}); reference model with every relative-risk factor free.")
    text = head + "\n\n" + "\n".join(lines) + "\n\n" + summary + "\n"
    repo_logs = task.parents[1] / "dev" / task.name / "evidence" / "logs"
    dest = repo_logs if repo_logs.exists() else Path(__file__).resolve().parent
    (dest / "profile_quantiles.log").write_text(text, encoding="utf-8")

"""Finite-sample identifiability of the scored quantities on the real hidden files (task 392762).

Rule (CLAUDE.md, "Finite-sample identifiability of every hidden file"; #392871 Test Accuracy FAIL x2): every
hidden file must determine every scored quantity well inside its tolerance. For each hidden file and each scored
quantity q (cascade_size[j], load_reduction[j], j = 0, 1, 2) the reference model is refitted with q pinned at
truth - tolerance and at truth + tolerance; everything else is maximised (branching matrix subject to the pin,
kernel parameters c_j and gamma_j, time-of-day profiles, the shared level's log-sd and switching probability).
The file passes if both boundary fits are at least 3.0 log-likelihood units worse than the free fit (the 2-df 95%
threshold the reviewers used; the 1-df threshold for one quantity is 1.92). A boundary outside the attainable
range (a cascade size below 0, a load reduction outside [0, 1]) has no admissible fit and is reported as such.

Likelihood: the reference's exact observed-data log-likelihood of its model (solution/estimate.py): the shared
level path of every shift integrated out by the forward recursion, the excitation compensator subtracted. The
scored quantities are computed from a fitted A exactly as the reference reports them (estimate.derived with the
recorded stop rates), so a pinned fit is precisely an estimate the verifier would score at the boundary.

Algorithm: expectation / conditional maximisation (ECM), the same for the free and the pinned fits, so both
values come from one implementation. E-step: the reference's level_posterior and pair_stats. CM-steps: the
level's log-sd, switching probability and profiles in closed form (as the reference); the kernel parameters
(c_j, gamma_j) with A fixed, on the exact pair weights (not the reference's lag histogram); then A with
the kernel fixed: maximise sum_ij T_ij log A_ij - A_ij M_j (closed
form A = T / M when free; SLSQP on log A with the pin as an equality constraint when pinned). Every CM-step
raises the expected complete-data log-likelihood, so the observed log-likelihood never decreases. The free
fit starts where the reference starts; every pinned fit starts from the free optimum, projected onto the pin.
The ECM map is accelerated by SQUAREM; each extrapolated point is projected back onto the pin before it is
evaluated, and it is accepted only if its log-likelihood is at least that of the plain ECM step. Iterations stop
when an accepted cycle gains less than TOL_LL three times in a row; the gain of one more plain ECM step is
recorded as the convergence check (last_step).

usage: python profile_scored.py <task_dir> <out.jsonl> [hidden_k ...]
"""
import json
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

TASK = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(TASK / "solution"))
import estimate as R  # noqa: E402

D, K, Q, DT = R.D, R.K, R.Q, R.DT
THRESHOLD = 3.0
TOL_LL = 1e-4
MAX_IT_FREE, MAX_IT_PIN = 3000, 1500    # ECM map evaluations
tests = (TASK / "tests" / "test_state.py").read_text(encoding="utf-8")
TOL = {"cascade_size": float(re.search(r"^TOL_K = ([0-9.]+)", tests, re.M).group(1)),
       "load_reduction": float(re.search(r"^TOL_R = ([0-9.]+)", tests, re.M).group(1))}


def quantity(A, lam, name, j):
    kappa, red = R.derived(A, lam)
    return float((kappa if name == "cascade_size" else red)[j])


def a_step(T, M, A0, lam, pin):
    """argmax sum T log A - A M (column j scaled by M_j), optionally subject to quantity(A) = target and
    spectral radius < 1. Returns A."""
    Mm = np.maximum(M[None, :], 1e-12)
    if pin is None:
        return T / Mm
    name, j, target = pin
    Tm = np.maximum(T, 0.0)

    def f(u):
        A = np.exp(u.reshape(D, D))
        return -(np.sum(Tm * u.reshape(D, D)) - np.sum(A * Mm)), -(Tm - A * Mm).ravel()

    def g(u):
        A = np.exp(u.reshape(D, D))
        if np.max(np.abs(np.linalg.eigvals(A))) >= 0.995:
            return 1e3
        return quantity(A, lam, name, j) - target

    def rho_ok(u):
        return 0.995 - np.max(np.abs(np.linalg.eigvals(np.exp(u.reshape(D, D)))))

    best = None
    for start in (A0, T / Mm):
        u0 = np.log(np.clip(start, 1e-6, None)).ravel()
        res = minimize(f, u0, jac=True, method="SLSQP", bounds=[(np.log(1e-8), np.log(5.0))] * (D * D),
                       constraints=[{"type": "eq", "fun": g}, {"type": "ineq", "fun": rho_ok}],
                       options={"maxiter": 500, "ftol": 1e-12})
        if abs(g(res.x)) < 1e-6 and rho_ok(res.x) >= 0 and (best is None or res.fun < best.fun):
            best = res
    if best is None:
        raise RuntimeError(f"A-step: no admissible A with {name}[{j}] = {target:.4f}")
    return np.exp(best.x.reshape(D, D))


def _gdens_np(s, cc, gg):
    z = 1.0 - (1.0 + R.L_CUT / cc) ** (-gg)
    return (gg / cc) * (1.0 + s / cc) ** (-(1.0 + gg)) / z


def pair_weights(P, A, cpar, gpar, zeta):
    """Exact E-step weights of every (child, parent) pair: rho = A[i, j] g_j(lag) zeta_child, the posterior
    probability that the parent caused the child. Returns, per causing station j, (lags, weights)."""
    c, pl, pk, lag = P["c"], P["pl"], P["pk"], P["lag"]
    cp = c[pl]
    rho = A[c[pk], cp] * _gdens_np(lag, cpar[cp], gpar[cp]) * zeta[pk]
    return [(lag[cp == j], rho[cp == j]) for j in range(D)]


def kernel_step(j, A, weights, cpar, gpar, P):
    """argmax over (c_j, gamma_j) of the exact expected complete-data log-likelihood with A fixed:
    sum over pairs with a station-j parent of rho log g(lag; c, gamma), minus a_j M_j(c, gamma), a_j = sum_i A_ij."""
    c, ca, cb, cn = P["c"], P["ca"], P["cb"], P["cn"]
    aj = float(A[:, j].sum())
    lags, w = weights[j]
    sel = np.where(c == j)[0]
    ca_j, cb_j, cn_j = ca[sel], cb[sel], cn[sel]
    cj = np.zeros(len(sel), np.int64)

    def obj(x):
        cc, gg = np.exp(x)
        v = float(np.sum(w * np.log(np.maximum(_gdens_np(lags, cc, gg), 1e-300))))
        Mj = R.masses(cj, ca_j, cb_j, cn_j, np.full(D, cc), np.full(D, gg))[0]
        return -(v - aj * Mj)

    res = minimize(obj, np.log([cpar[j], gpar[j]]), method="L-BFGS-B",
                   bounds=[(np.log(0.05), np.log(300.0)), (np.log(0.05), np.log(5.0))],
                   options={"maxiter": 200, "ftol": 1e-13, "gtol": 1e-9})
    return np.exp(res.x) if res.fun <= obj(np.log([cpar[j], gpar[j]])) else np.array([cpar[j], gpar[j]])


def _pack(th):
    return np.concatenate([np.log(np.maximum(th["A"], 1e-12)).ravel(), np.log(th["cpar"]), np.log(th["gpar"]),
                           np.log(np.maximum(th["phi"], 1e-12)).ravel(), [np.log(th["sigma"])],
                           [np.log(th["p"] / (1.0 - th["p"]))]])


def _unpack(x):
    i = 0
    A = np.exp(x[i:i + D * D]).reshape(D, D); i += D * D
    cpar = np.clip(np.exp(x[i:i + D]), 0.05, 300.0); i += D
    gpar = np.clip(np.exp(x[i:i + D]), 0.05, 5.0); i += D
    phi = np.exp(x[i:i + D * K]).reshape(D, K); i += D * K
    sigma = float(np.clip(np.exp(x[i]), 0.02, 3.0)); i += 1
    p = float(np.clip(1.0 / (1.0 + np.exp(-x[i])), 1e-5, 0.5))
    return dict(A=A, cpar=cpar, gpar=gpar, phi=phi, sigma=sigma, p=p)


def em_map(P, lam, th, pin):
    """One ECM iteration: returns (log-likelihood at th, next th)."""
    c, binidx, step, expo, sbin, nst, nsteps = (P[k] for k in ("c", "binidx", "step", "expo", "sbin", "nst", "nsteps"))
    ca, cb, cn, kptr, pl, lag, lagbin = (P[k] for k in ("ca", "cb", "cn", "kptr", "pl", "lag", "lagbin"))
    A, cpar, gpar, phi = (np.array(th[k], dtype=float) for k in ("A", "cpar", "gpar", "phi"))
    sigma, p = th["sigma"], th["p"]
    logL = np.linspace(-R.LOG_RANGE, R.LOG_RANGE, Q); Lq = np.exp(logL)
    ntrans = (nst - 1) * (nsteps // nst)
    e = R.excite(c, kptr, pl, lag, A, cpar, gpar)
    lw = -0.5 * (logL / sigma) ** 2; lw -= np.log(np.sum(np.exp(lw)))
    r, zeta, EL, jumps, ss2, ndraw, ll = R.level_posterior(c, binidx, step, e, phi, expo, sbin, nst, nsteps, Lq, lw, p)
    Mj = R.masses(c, ca, cb, cn, cpar, gpar)
    ll -= (A * Mj[None, :]).sum()                         # observed log-likelihood at th
    T, hist, lagsum = R.pair_stats(c, kptr, pl, lag, lagbin, A, cpar, gpar, zeta)
    sigma = float(np.sqrt(ss2 / ndraw))
    p = min(max(jumps / ntrans, 1e-5), 0.5)
    num = np.zeros((D, K)); np.add.at(num, (c, binidx), r)
    den = np.zeros(K); np.add.at(den, sbin, EL * expo)
    phi = np.maximum(num / np.maximum(den[None, :], 1e-12), 1e-12)
    weights = pair_weights(P, A, cpar, gpar, zeta)
    for j in range(D):
        if T[:, j].sum() > 1e-9:
            cpar[j], gpar[j] = kernel_step(j, A, weights, cpar, gpar, P)
    Mj = R.masses(c, ca, cb, cn, cpar, gpar)
    A = a_step(T, Mj, A, lam, pin)
    return float(ll), dict(A=A, cpar=cpar, gpar=gpar, phi=phi, sigma=sigma, p=p)


def project(P, lam, th, pin):
    """Nearest point on the pin (same A-step with T = A * M): keeps every evaluated point feasible."""
    if pin is None:
        return th
    Mj = R.masses(P["c"], P["ca"], P["cb"], P["cn"], th["cpar"], th["gpar"])
    return dict(th, A=a_step(np.asarray(th["A"]) * Mj[None, :], Mj, np.asarray(th["A"]), lam, pin))


def ecm(P, lam, state, pin=None, max_it=MAX_IT_FREE):
    """ECM accelerated by SQUAREM (Varadhan & Roland 2008, scheme S3, monotone version). Every accepted
    point is feasible (projected onto the pin) and has a log-likelihood at least that of the plain ECM
    step it replaces, so the accepted log-likelihoods never decrease. Stops when an accepted cycle gains
    less than TOL_LL three times in a row; then one plain ECM step measures the remaining gain."""
    th = project(P, lam, {k: (np.array(v, dtype=float) if k in ("A", "cpar", "gpar", "phi") else v)
                          for k, v in state.items() if k in ("A", "cpar", "gpar", "phi", "sigma", "p")}, pin)
    maps, small, trace = 0, 0, []
    ll0 = None
    while maps < max_it:
        l0, th1 = em_map(P, lam, th, pin)
        l1, th2 = em_map(P, lam, th1, pin)
        maps += 2
        ll0 = l0 if ll0 is None else ll0
        x0, x1, x2 = _pack(th), _pack(th1), _pack(th2)
        rr = x1 - x0; v = x2 - x1 - rr
        alpha = -np.sqrt(rr @ rr) / max(np.sqrt(v @ v), 1e-300)
        alpha = min(alpha, -1.0)
        new, lnew = th2, None
        while alpha < -1.0:
            cand = project(P, lam, _unpack(x0 - 2 * alpha * rr + alpha ** 2 * v), pin)
            lc, after = em_map(P, lam, cand, pin)
            maps += 1
            if np.isfinite(lc) and lc >= l1:
                new, lnew = after, lc                     # stabilising ECM step after the extrapolation
                break
            alpha = (alpha - 1.0) / 2.0
        gain = (lnew if lnew is not None else l1) - l0
        trace.append(float(lnew if lnew is not None else l1))
        small = small + 1 if gain < TOL_LL else 0
        th = new
        if small >= 3:
            break
    l_end, th_next = em_map(P, lam, th, pin)
    l_next, _ = em_map(P, lam, th_next, pin)
    maps += 2
    drops = [trace[i] - trace[i + 1] for i in range(len(trace) - 1) if trace[i + 1] < trace[i] - 1e-6]
    return dict(ll=max(l_end, l_next), iters=maps, converged=small >= 3, last_step=l_next - l_end,
                max_drop=max(drops, default=0.0), A=np.asarray(th_next["A"] if l_next >= l_end else th["A"]).tolist(),
                cpar=np.asarray(th["cpar"]).tolist(), gpar=np.asarray(th["gpar"]).tolist(),
                phi=np.asarray(th["phi"]).tolist(), sigma=th["sigma"], p=th["p"])


def main():
    out = Path(sys.argv[2])
    truth_all = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())
    names = sys.argv[3:] or sorted(truth_all)
    for ds in names:
        truth = truth_all[ds]
        tmp = Path(tempfile.mkdtemp(prefix="prof_"))
        for f in (TASK / "tests" / "data" / ds).iterdir():
            shutil.copy(f, tmp / f.name.replace("hidden_", ""))
        P = R.prep(str(tmp)); lam = R.empirical_rates(str(tmp)); shutil.rmtree(tmp)
        n = np.bincount(P["c"], minlength=D).astype(float)
        start = dict(A=np.full((D, D), 0.05), cpar=np.full(D, 3.0), gpar=np.full(D, 0.6),
                     phi=np.repeat((0.5 * n / P["expo"].sum())[:, None], K, 1), sigma=0.4, p=1.0 - np.exp(-DT / 600.0))
        t0 = time.time()
        free = ecm(P, lam, start)
        Af = np.asarray(free["A"])
        rec = dict(dataset=ds, kind="free", ll=free["ll"], iters=free["iters"], converged=free["converged"],
                   last_step=free["last_step"], max_drop=free["max_drop"], seconds=round(time.time() - t0, 1),
                   cascade_size=R.derived(Af, lam)[0].tolist(), load_reduction=R.derived(Af, lam)[1].tolist(), A=free["A"])
        print(json.dumps(rec), flush=True)
        with open(out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        for name in ("cascade_size", "load_reduction"):
            for j in range(D):
                for side in (-1, 1):
                    target = truth[name][j] + side * TOL[name]
                    rec = dict(dataset=ds, kind="pin", quantity=f"{name}[{j}]", side=side, truth=truth[name][j],
                               target=target, free_estimate=quantity(Af, lam, name, j))
                    lo, hi = (0.0, np.inf) if name == "cascade_size" else (0.0, 1.0)
                    if not lo <= target <= hi:
                        rec.update(status="unattainable", delta_ll=None)
                    else:
                        t0 = time.time()
                        try:
                            fit = ecm(P, lam, free, pin=(name, j, target), max_it=MAX_IT_PIN)
                            dl = free["ll"] - fit["ll"]
                            rec.update(status="pass" if dl >= THRESHOLD else "FAIL", delta_ll=dl, iters=fit["iters"],
                                       converged=fit["converged"], last_step=fit["last_step"], max_drop=fit["max_drop"],
                                       seconds=round(time.time() - t0, 1), A=fit["A"])
                        except RuntimeError as exc:
                            rec.update(status="unattainable", delta_ll=None, note=str(exc))
                    print(json.dumps(rec), flush=True)
                    with open(out, "a") as fh:
                        fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()

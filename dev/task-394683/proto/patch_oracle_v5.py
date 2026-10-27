"""v5: three-state stage from direct velocity-spread starts (plus the two-state-derived ones), L-BFGS-B with tight
stopping tolerances, Powell polish of the best candidate; starts run two at a time."""
from pathlib import Path

p = Path(__file__).resolve().parents[3] / "tasks/task-394683/solution/estimate.py"
s = p.read_text(encoding="utf-8")
old = s[s.index("def lbfgs(fun, x0, K):"):s.index("def main():")]
new = '''def lbfgs(fun, x0, K):
    """L-BFGS-B with finite-difference gradients, unbounded (every parameter is a logarithm, so positivity is built
    in; bounds made the line search stall at the start) and tight stopping tolerances (the defaults stopped well
    short of the optimum); the likelihood's own guard rejects numerically unreliable regions."""
    return minimize(fun, x0, method="L-BFGS-B", options={"maxiter": 1000, "maxfun": 8000, "ftol": 1e-13, "gtol": 1e-7})


def _run_start(args):
    """One optimisation run (worker of the process pool): (segs, taus, K, x0, polish) -> (nll, x, nfev)."""
    segs, taus, K, x0, polish = args
    lik = Likelihood(segs, taus, K)
    res = lbfgs(lik.negloglik, x0, K)
    nfev = int(res.nfev)
    if polish:                                              # derivative-free polish of a converged candidate
        pol = minimize(lik.negloglik, res.x, method="Powell", options={"maxfev": 1500, "xtol": 1e-6, "ftol": 1e-9})
        nfev += int(pol.nfev)
        if pol.fun < res.fun:
            res = pol
    return float(res.fun), res.x, nfev


def _best_of(segs, taus, K, starts, label, polish=False):
    """The best of several runs, run two at a time (the runs use at most 2 CPUs)."""
    import multiprocessing
    jobs = [(segs, taus, K, x0, polish) for x0 in starts]
    ctx = multiprocessing.get_context("fork") if hasattr(os, "fork") else multiprocessing.get_context("spawn")
    with ctx.Pool(2) as pool:
        results = pool.map(_run_start, jobs)
    for nll, x, nfev in results:
        print(f"[fit] {label} start: nll {nll:.3f} after {nfev} evaluations ({time.time() - T0:.0f} s)", flush=True)
    return min(results, key=lambda r: r[0])


def fit(dets, taus):
    """Maximum likelihood. Two-state stage from three moment-based starts (velocity spreads around the mean
    velocity); three-state stage from direct velocity-spread starts plus starts built on the two-state optimum (third
    state fast, slow or intermediate); the best candidates of each stage are polished (Powell) and the fit with the
    higher likelihood is the answer (a two-state chain is a member of the three-state class, so no model selection is
    involved)."""
    segs = np.diff(np.concatenate([[0.0], dets]))
    vbar = segs.sum() / taus.sum(axis=1).mean()
    rate = 1.5 / taus.sum(axis=1).mean()
    starts2 = [np.concatenate([np.log(vbar * np.array(sp)), np.full(2, np.log(rate)), [np.log(0.02)]])
               for sp in ((1.5, 0.6), (1.2, 0.85), (2.0, 0.4))]
    nll2, x2, _ = _best_of(segs, taus, 2, starts2, "two-state")
    starts3 = [np.concatenate([np.log(vbar * np.array(sp)), np.full(6, np.log(rate)), [np.log(0.02)]])
               for sp in ((1.8, 1.0, 0.4), (1.5, 0.9, 0.5))]
    starts3 += [extend_to_three(x2, w) for w in ("fast", "slow", "mid")]
    nll3, x3, _ = _best_of(segs, taus, 3, starts3, "three-state")
    # polish the two best candidates (one per stage) with the derivative-free Powell search
    (nll2, x2, _), (nll3, x3, _) = _best_of(segs, taus, 2, [x2], "two-state polish", polish=True), \\
        _best_of(segs, taus, 3, [x3], "three-state polish", polish=True)
    if nll3 <= nll2:
        return unpack(x3, 3), nll3
    return unpack(x2, 2), nll2


'''
s = s.replace(old, new)
p.write_text(s, encoding="utf-8", newline="\n")
import ast
ast.parse(s)
print("v5 applied")

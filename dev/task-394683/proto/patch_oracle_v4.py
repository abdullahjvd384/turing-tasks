"""v4: three three-state starts (extra state faster, slower, intermediate), starts run in parallel on 2 processes,
27-node inversion (density mass accurate to 1e-4, 30 % cheaper than 39 nodes)."""
from pathlib import Path

p = Path(__file__).resolve().parents[3] / "tasks/task-394683/solution/estimate.py"
s = p.read_text(encoding="utf-8")
rep = [
    ("def invert(fhat, t, A=22.0, N=24, M=14):", "def invert(fhat, t, A=20.0, N=15, M=11):"),
    ("def cdf(t, L, v, Q, D, pi0):\n    return invert(lambda s: np.einsum(\"i,nij->n\", pi0, psi(s, L, v, Q, D)) / s, t)",
     "def cdf(t, L, v, Q, D, pi0):\n    return invert(lambda s: np.einsum(\"i,nij->n\", pi0, psi(s, L, v, Q, D)) / s, t, A=22.0, N=24, M=14)"),
]
for a, b in rep:
    assert a in s, a[:60]
    s = s.replace(a, b)
old = s[s.index("def extend_to_three(theta2):"):s.index("def main():")]
new = '''def extend_to_three(theta2, where="fast"):
    """A three-state start from a two-state fit: the third state's velocity is placed above both ("fast"), below both
    ("slow") or between them ("mid"), with moderate rates in and out, so the two-state optimum is nearly contained in
    the start and the three starts explore the three ways a third state can sit."""
    v, Q, D = unpack(theta2, 2)
    third = {"fast": 1.3 * max(v), "slow": 0.5 * min(v), "mid": float(np.sqrt(v[0] * v[1]))}[where]
    v3 = np.log([v[0], v[1], third])
    r = np.exp(theta2[2:4])
    small = max(0.3 * r.mean(), 2e-2)
    rates = [r[0], small, r[1], small, small, small]      # (1->2, 1->3, 2->1, 2->3, 3->1, 3->2)
    return np.concatenate([v3, np.log(rates), [np.log(D)]])


def lbfgs(fun, x0, K):
    """L-BFGS-B with finite-difference gradients, default options, unbounded: every parameter is a logarithm, so
    positivity is built in (bounds made the line search stall at the start), and the likelihood's own guard rejects
    numerically unreliable regions."""
    return minimize(fun, x0, method="L-BFGS-B", options={"maxiter": 500, "maxfun": 6000})


def _run_start(args):
    """One L-BFGS-B run (worker of the process pool): (segs, taus, K, x0) -> (nll, x, nfev)."""
    segs, taus, K, x0 = args
    lik = Likelihood(segs, taus, K)
    res = lbfgs(lik.negloglik, x0, K)
    return float(res.fun), res.x, int(res.nfev)


def _best_of(segs, taus, K, starts, label):
    """The best of several L-BFGS-B runs, run two at a time (the runs use at most 2 CPUs)."""
    import multiprocessing
    jobs = [(segs, taus, K, x0) for x0 in starts]
    ctx = multiprocessing.get_context("fork") if hasattr(os, "fork") else multiprocessing.get_context("spawn")
    with ctx.Pool(2) as pool:
        results = pool.map(_run_start, jobs)
    for (nll, x, nfev), x0 in zip(results, starts):
        print(f"[fit] {label} start: nll {nll:.3f} after {nfev} evaluations ({time.time() - T0:.0f} s)", flush=True)
    return min(results, key=lambda r: r[0])


def fit(dets, taus):
    """Maximum likelihood. Two-state stage from three moment-based starts (velocity spreads around the mean
    velocity), best likelihood kept; three-state stage from three starts built on that optimum (third state fast,
    slow or intermediate), best likelihood kept (a two-state chain is a member of the three-state class, so no model
    selection is involved: the answer is the fit with the higher likelihood). Each run is L-BFGS-B to convergence."""
    segs = np.diff(np.concatenate([[0.0], dets]))
    vbar = segs.sum() / taus.sum(axis=1).mean()
    rate = 2.0 / taus.sum(axis=1).mean()
    starts2 = [np.concatenate([np.log(vbar * np.array(sp)), np.full(2, np.log(rate)), [np.log(0.02)]])
               for sp in ((1.5, 0.6), (1.2, 0.85), (2.0, 0.4))]
    nll2, x2, _ = _best_of(segs, taus, 2, starts2, "two-state")
    starts3 = [extend_to_three(x2, w) for w in ("fast", "slow", "mid")]
    nll3, x3, _ = _best_of(segs, taus, 3, starts3, "three-state")
    if nll3 <= nll2:
        return unpack(x3, 3), nll3
    return unpack(x2, 2), nll2


'''
s = s.replace(old, new)
# the two-state start helper used by evidence scripts stays; the docstring of the module mentions 39 nodes
s = s.replace("(Abate & Whitt 1995; 39 nodes, so that every density matrix integrates to\none within 1e-5, which the likelihood checks)",
              "(Abate & Whitt 1995; 27 nodes, so that every density matrix integrates to\none within 1e-4, which the likelihood checks)")
s = s.replace("run to convergence from three moment-based starts (two states) and then from the best\ntwo-state optimum (three states).",
              "run to convergence from three moment-based starts (two states) and then from three starts built on the\nbest two-state optimum (three states); the starts of each stage run two at a time.")
p.write_text(s, encoding="utf-8", newline="\n")
import ast
ast.parse(s)
print("v4 applied")

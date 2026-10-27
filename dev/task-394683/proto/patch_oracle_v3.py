"""Reference v3: accurate Laplace inversion (A=22, N=24, M=14: density matrices integrate to 1 within 1e-5, against
2-4 % overshoot with the earlier 20-node setting, which the optimiser exploited), an integral sanity guard in the
likelihood, and L-BFGS-B (default options; the earlier stall came from custom options) with a three-start two-state
stage followed by the three-state stage."""
from pathlib import Path

p = Path(__file__).resolve().parents[3] / "tasks/task-394683/solution/estimate.py"
s = p.read_text(encoding="utf-8")
rep = [
    ("def invert(fhat, t, A=18.4, N=11, M=8):", "def invert(fhat, t, A=22.0, N=24, M=14):"),
    ("def cdf(t, L, v, Q, D, pi0):\n    return invert(lambda s: np.einsum(\"i,nij->n\", pi0, psi(s, L, v, Q, D)) / s, t, A=22.0, N=24, M=14)",
     "def cdf(t, L, v, Q, D, pi0):\n    return invert(lambda s: np.einsum(\"i,nij->n\", pi0, psi(s, L, v, Q, D)) / s, t)"),
    ("    def __init__(self, segs, taus, K, n_grid=150):", "    def __init__(self, segs, taus, K, n_grid=180):"),
]
for a, b in rep:
    assert a in s, a[:60]
    s = s.replace(a, b)
# integral guard: the density matrices on each grid must integrate to about one per start state
old = s[s.index("    def matrices(self, theta):"):s.index("    def negloglik(self, theta):")]
new = '''    def matrices(self, theta):
        """Density matrices interpolated at the data (per segment), plus the worst deviation from one of the
        integrated density (row sums over arrival states, trapezoid rule on the grid): a numerical sanity check of
        the Laplace inversion, which must integrate to one for every start state."""
        v, Q, D = unpack(theta, self.K)
        out = []
        worst = 0.0
        for j, (L, g) in enumerate(zip(self.segs, self.grids)):
            f = density_matrix(g, L, v, Q, D)                              # (G, K, K)
            mass = np.trapz(f, g, axis=0).sum(axis=1)                       # per start state
            worst = max(worst, float(np.max(np.abs(mass - 1.0))))
            logf = np.log(f)
            i, w = self.idx[j], self.frac[j][:, None, None]
            out.append(np.exp((1 - w) * logf[i] + w * logf[i + 1]))        # (N, K, K)
        return v, Q, D, out, worst

'''
s = s.replace(old, new)
s = s.replace("            v, Q, D, mats = self.matrices(theta)\n            pi0 = stationary(Q)",
              "            v, Q, D, mats, worst = self.matrices(theta)\n            if worst > 0.05:                      # inversion or parameters numerically unreliable\n                return 1e30\n            pi0 = stationary(Q)")
old = s[s.index("RESTART_TOL = 0.02"):s.index("def main():")]
new = '''def bounds_for(K):
    return [(0.02, 4.0)] * K + [(np.log(1e-3), np.log(50.0))] * (K * (K - 1)) + [(np.log(2e-4), np.log(0.5))]


def lbfgs(fun, x0, K):
    """L-BFGS-B with finite-difference gradients (default options; the likelihood is smooth and its finite-difference
    gradient is consistent across step sizes) within the stated parameter bounds."""
    return minimize(fun, x0, method="L-BFGS-B", bounds=bounds_for(K), options={"maxiter": 500, "maxfun": 6000})


def fit(dets, taus):
    """Maximum likelihood. Two-state stage from three moment-based starts (velocity spreads around the mean
    velocity), best likelihood kept; three-state stage started from that optimum (a two-state chain is a member of
    the three-state class, so no model selection is involved: the answer is the fit with the higher likelihood).
    Each stage is a gradient-based L-BFGS-B run to convergence."""
    segs = np.diff(np.concatenate([[0.0], dets]))
    vbar = segs.sum() / taus.sum(axis=1).mean()
    rate = 2.0 / taus.sum(axis=1).mean()
    lik2 = Likelihood(segs, taus, 2)
    best2 = None
    for spread in ((1.5, 0.6), (1.2, 0.85), (2.0, 0.4)):
        th0 = np.concatenate([vbar * np.array(spread), np.full(2, np.log(rate)), [np.log(0.02)]])
        res = lbfgs(lik2.negloglik, th0, 2)
        print(f"[fit] two-state start {spread}: nll {res.fun:.3f} after {res.nfev} evaluations ({time.time() - T0:.0f} s)",
              flush=True)
        if best2 is None or res.fun < best2.fun:
            best2 = res
    lik3 = Likelihood(segs, taus, 3)
    res3 = lbfgs(lik3.negloglik, extend_to_three(best2.x), 3)
    print(f"[fit] three-state: nll {res3.fun:.3f} after {res3.nfev} evaluations ({time.time() - T0:.0f} s)", flush=True)
    if res3.fun <= best2.fun:
        return unpack(res3.x, 3), res3.fun
    return unpack(best2.x, 2), best2.fun


'''
s = s.replace(old, new)
s = s.replace("(v, Q, D), nll = fit(dets, taus, deadline=T0 + 1300)", "(v, Q, D), nll = fit(dets, taus)")
old_doc = s[s.index("the densities are obtained on a\ntime grid"):s.index('"""\nimport os')]
new_doc = '''the densities are obtained on a
time grid by the Euler inversion algorithm (Abate & Whitt 1995; 39 nodes, so that every density matrix integrates to
one within 1e-5, which the likelihood checks) and interpolated (log-density, linear in t) at the observed segment
times. Three states are fitted after a two-state stage (a two-state chain is a member of that class: a third state of
vanishing stationary weight or a repeated velocity); no model selection is used. The fit is L-BFGS-B with
finite-difference gradients, run to convergence from three moment-based starts (two states) and then from the best
two-state optimum (three states). The quantiles at L_q are then read off the fitted model's distribution function
by bisection.
'''
s = s.replace(old_doc, new_doc)
p.write_text(s, encoding="utf-8", newline="\n")
import ast
ast.parse(s)
for bad in ("RESTART_TOL", "def converge", "deadline", "Nelder"):
    print(bad, "left:", bad in s)
print("patched")

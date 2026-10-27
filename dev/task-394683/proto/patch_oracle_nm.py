"""Switch the reference's optimiser to Nelder-Mead (L-BFGS-B with finite differences stalled at the start)."""
from pathlib import Path

p = Path(__file__).resolve().parents[3] / "tasks/task-394683/solution/estimate.py"
s = p.read_text(encoding="utf-8")
old = s[s.index("def fit(dets, taus, deadline):"):s.index("def main():")]
new = '''def fit(dets, taus, deadline):
    """Two-state maximum likelihood from the moment start (Nelder-Mead), then the three-state fit started from it
    (the stated class has at most three states; a two-state chain is a member of the three-state class, so no model
    selection is involved: the three-state fit is the answer unless it does not improve the likelihood, in which case
    it has converged to the two-state solution). Nelder-Mead is used because finite-difference quasi-Newton steps
    stall on the interpolated likelihood."""
    segs = np.diff(np.concatenate([[0.0], dets]))
    lik2 = Likelihood(segs, taus, 2)
    res2 = minimize(lik2.negloglik, initial_guess(dets, taus), method="Nelder-Mead",
                    options={"maxfev": 700, "xatol": 1e-5, "fatol": 1e-5, "adaptive": True})
    print(f"[fit] two-state: nll {res2.fun:.3f} after {res2.nfev} evaluations ({time.time() - T0:.0f} s)", flush=True)
    lik3 = Likelihood(segs, taus, 3)
    res3 = minimize(lik3.negloglik, extend_to_three(res2.x), method="Nelder-Mead",
                    options={"maxfev": 900, "xatol": 1e-5, "fatol": 1e-5, "adaptive": True})
    print(f"[fit] three-state: nll {res3.fun:.3f} after {res3.nfev} evaluations ({time.time() - T0:.0f} s)", flush=True)
    if time.time() < deadline and res3.fun <= res2.fun:
        pol = minimize(lik3.negloglik, res3.x, method="Nelder-Mead",
                       options={"maxfev": 500, "xatol": 1e-6, "fatol": 1e-7, "adaptive": True})
        if pol.fun < res3.fun:
            res3 = pol
        print(f"[fit] polish: nll {res3.fun:.3f} ({time.time() - T0:.0f} s)", flush=True)
    if res3.fun <= res2.fun:
        return unpack(res3.x, 3), res3.fun
    return unpack(res2.x, 2), res2.fun


'''
s = s.replace(old, new)
s = s.replace("The fit is L-BFGS-B over the\nlog-rates, the velocities and log D from a moment-based start, followed by a short Nelder-Mead polish.",
              "The fit is Nelder-Mead over the\nvelocities, the log-rates and log D from a moment-based start (two states), then three states from that fit.")
s = s.replace("def bounds_for(K):\n    return [(0.02, 4.0)] * K + [(np.log(1e-3), np.log(50.0))] * (K * (K - 1)) + [(np.log(2e-4), np.log(0.5))]\n\n\n", "")
# guard against absurd parameter excursions inside the likelihood
s = s.replace("            if np.any(pi0 < -1e-9) or np.any(v <= 0):\n                return 1e30",
              "            if np.any(pi0 < -1e-9) or np.any(v <= 0) or np.any(v > 5.0) or D > 1.0 or D < 1e-5 \\\n                    or np.any(np.abs(theta[K:-1]) > 8.0):\n                return 1e30")
s = s.replace("    def negloglik(self, theta):\n        if not np.all(np.isfinite(theta)):\n            return 1e30\n        try:\n            v, Q, D, mats = self.matrices(theta)",
              "    def negloglik(self, theta):\n        K = self.K\n        if not np.all(np.isfinite(theta)):\n            return 1e30\n        try:\n            v, Q, D, mats = self.matrices(theta)")
p.write_text(s, encoding="utf-8", newline="\n")
import ast
ast.parse(s)
print("oracle patched; L-BFGS mentions left:", s.count("L-BFGS"))

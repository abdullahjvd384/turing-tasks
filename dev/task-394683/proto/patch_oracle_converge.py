"""Make the reference's fit converge (platform oracle check 2026-10-27: hidden_3 t90 -2.4 % from a fit stopped at the
900 + 500 evaluation caps; the same code stopped elsewhere on another machine). New fit: Nelder-Mead restarted from
its own best point until a restart improves the log-likelihood by less than RESTART_TOL, under a time budget."""
from pathlib import Path

p = Path(__file__).resolve().parents[3] / "tasks/task-394683/solution/estimate.py"
s = p.read_text(encoding="utf-8")
old = s[s.index("def fit(dets, taus, deadline):"):s.index("def main():")]
new = '''RESTART_TOL = 0.02        # a restart that improves the log-likelihood by less than this ends the stage


def converge(fun, x0, deadline, maxfev=1500, max_restarts=12):
    """Nelder-Mead restarted from its own best point until a restart improves the objective by less than
    RESTART_TOL (Nelder-Mead stagnates on a collapsed simplex; a fresh simplex around the best point resumes the
    descent), or until the time budget is used up. Deterministic: no random numbers."""
    best = minimize(fun, x0, method="Nelder-Mead",
                    options={"maxfev": maxfev, "xatol": 1e-6, "fatol": 1e-7, "adaptive": True})
    for _ in range(max_restarts):
        if time.time() > deadline:
            break
        res = minimize(fun, best.x, method="Nelder-Mead",
                       options={"maxfev": maxfev, "xatol": 1e-6, "fatol": 1e-7, "adaptive": True})
        improved = best.fun - res.fun
        if res.fun < best.fun:
            best = res
        print(f"[fit]   restart: nll {best.fun:.3f} (improvement {improved:.4f}, {res.nfev} evaluations, "
              f"{time.time() - T0:.0f} s)", flush=True)
        if improved < RESTART_TOL:
            break
    return best


def fit(dets, taus, deadline):
    """Two-state maximum likelihood from the moment start, then the three-state fit started from it (the stated class
    has at most three states; a two-state chain is a member of the three-state class, so no model selection is
    involved: the answer is the fit with the higher likelihood, which is the three-state one unless it converged to
    the two-state solution). Each stage is run to convergence by restarted Nelder-Mead (converge); finite-difference
    quasi-Newton steps stall on the interpolated likelihood."""
    segs = np.diff(np.concatenate([[0.0], dets]))
    lik2 = Likelihood(segs, taus, 2)
    res2 = converge(lik2.negloglik, initial_guess(dets, taus), deadline, maxfev=800, max_restarts=6)
    print(f"[fit] two-state: nll {res2.fun:.3f} ({time.time() - T0:.0f} s)", flush=True)
    lik3 = Likelihood(segs, taus, 3)
    res3 = converge(lik3.negloglik, extend_to_three(res2.x), deadline, maxfev=1500, max_restarts=12)
    print(f"[fit] three-state: nll {res3.fun:.3f} ({time.time() - T0:.0f} s)", flush=True)
    if res3.fun <= res2.fun:
        return unpack(res3.x, 3), res3.fun
    return unpack(res2.x, 2), res2.fun


'''
s = s.replace(old, new)
s = s.replace("(v, Q, D), nll = fit(dets, taus, deadline=T0 + 900)", "(v, Q, D), nll = fit(dets, taus, deadline=T0 + 1100)")
s = s.replace("    def __init__(self, segs, taus, K, n_grid=220):", "    def __init__(self, segs, taus, K, n_grid=180):")
s = s.replace("The fit is Nelder-Mead over the\nvelocities, the log-rates and log D from a moment-based start (two states), then three states from that fit.",
              "The fit is restarted Nelder-Mead over the\nvelocities, the log-rates and log D, run to convergence from a moment-based start (two states), then three states\nfrom that fit (converge: restarts from the best point until a restart no longer improves the likelihood).")
p.write_text(s, encoding="utf-8", newline="\n")
import ast
ast.parse(s)
print("patched; deadline 1100 s, n_grid 180, restarted NM")

"""Build tasks/task-404488/solution/estimate.py from the prototype ref.py (truth-based diagnostics removed)."""
s = open("ref.py", encoding="utf-8").read()

DOC = '''"""Reference estimator for superseded-reaction reflexivity (task 404488).

Model (the stated one, with the unstated parts made flexible):
  * decisions: a decision is exogenous or evoked; its primary (first) trade may be followed by legs (later trades of
    the same decision) 0.01-2 s after it; legs never lead bursts; every trade of a decision has its cause;
  * evocation with decision-level supersession: a trade y of instrument j is LIVE until 0.05 s after the first later
    trade on instrument j that belongs to a different decision (inf if none); the rate of evoked primary trades on
    instrument i is lam_i(t) = sum over live trades y of B[i, c_y] g_{c_y}(t - t_y), g the stated truncated power law
    shifted by the 0.05-s latency (c in [2, 20] s, gamma in [0.4, 0.9]);
  * exogenous primaries: Cox process L_i(t) phi_i(hour), phi a 24-bin daily profile, L_i a hidden level on a
    41-point log grid with a jump-or-drift Markov transition per 60-s step (stay / move one grid point with
    probability a each way, or with probability p a fresh draw from a log-normal prior); p, a, the prior sd are fitted;
  * bursts: count law p_n (n = 0..15), leg-instrument matrix and an 8-bin delay histogram, unrestricted, shared by
    every decision.

Fit: stochastic EM (Celeux and Diebolt 1985). Each sweep: forward filtering / backward sampling of the level paths
from the exogenous primaries (Carter and Kohn 1994); a Gibbs sweep over the trades in time order, each trade's role
(exogenous primary, evoked primary, or leg of an earlier primary within 2 s) drawn from its exact full conditional.
Because a role change can change the trade's decision, the conditional includes the change of the survival of the
live run of the trade's instrument just before it and of the trade itself: the compensator change and the change of
the evoked rate at every later evoked primary trade in the affected window (the conditional is checked against
brute-force complete-data likelihoods in solution/evidence/gibbs_unit_test.txt). M-step: B and (c_j, gamma_j) by the
exact likelihood with the parents integrated out (responsibilities) and each parent's exposure G_j(e_y - t_y) up to
the end of its liveness (or of the record); the burst law, the profile and the level parameters by counts.
Reported (averages over the second half of 400 sweeps, fixed seed):
  A = (I + M) B with M[i][k] = E[n] mix[k][i]; the endogenous fraction as the Rao-Blackwellised probability that a
  trade's decision is evoked; the abandoned share of instrument j as the mean over its trades of 1 - G_j(e_y - t_y).
The liveness rule has two alternatives used only by the negative controls (mode "lastprint": every later trade on
the instrument supersedes; "linear": nothing is superseded; "merge2": trades within 2 s of a run's first trade on an
instrument count as one decision) and two level options (nolevel, a Gaussian smoother of width W seconds).

usage: python3 estimate.py --data-dir DIR --output FILE.json
"""'''

start = s.index("import os")
s = DOC + "\n" + s[start:]
s = s.replace("MODE_FULL, MODE_LAST, MODE_LIN = 0, 1, 2", "MODE_FULL, MODE_LAST, MODE_LIN = 0, 1, 2\nSWEEPS = 400")
s = s.replace(
    'def fit(data_dir, mode="full", sweeps=300, seed=0, nolevel=False, verbose=False, init_truth=False, fix_roles=False, '
    'use_true_level=False, fix_kernel=False, gamma_known=0.0):\n    gpar0 = gamma_known\n',
    'def fit(data_dir, mode="full", sweeps=SWEEPS, seed=0, level="markov", verbose=False):\n')
s = s.replace('    md = {"full": MODE_FULL, "lastprint": MODE_LAST, "linear": MODE_LIN}[mode]\n',
              '    md = {"full": MODE_FULL, "lastprint": MODE_LAST, "linear": MODE_LIN, "merge2": MODE_LAST}[mode]\n')
s = s.replace("gpar = np.full(D, gamma_known if gamma_known else 0.6)", "gpar = np.full(D, 0.6)")
a = s.index("    if init_truth:\n")
b = s.index("    true_level = np.load(")
b2 = s.index("\n", b) + 1
s = s[:a] + '''    grp = None
    if mode == "merge2":                         # heuristic decisions: runs of an instrument's trades within 2 s
        grp = np.zeros(N, np.int64)
        start_t = np.full(D, -INF); gid = np.full(D, -1, np.int64)
        for k in range(N):
            j = c[k]
            if t[k] - start_t[j] > 2.0:
                start_t[j] = t[k]; gid[j] = k
            grp[k] = gid[j]
''' + s[b2:]
s = s.replace("    recompute_S(t, c, dec, nxt, md, S)\n    burn = sweeps // 2",
              "    _liveness(t, c, dec, nxt, md, S, grp)\n    burn = sweeps // 2")
s = s.replace('''            if true_level is not None:
                path[i] = np.clip(np.round((np.log(true_level[i, :nst]) + LOGSPAN) / (2 * LOGSPAN) * (Q - 1)), 0, Q - 1)
            elif nolevel:
                path[i] = Q // 2''', '''            if level == "none":
                path[i] = Q // 2
            elif level.startswith("smooth:"):
                w = float(level.split(":")[1]) / DT
                lv = gaussian_filter1d(cnt, w, mode="nearest") / np.maximum(gaussian_filter1d(expo, w, mode="nearest"), 1e-12)
                lv = lv / max(np.mean(lv), 1e-12)
                path[i] = np.clip(np.round((np.log(np.maximum(lv, 1e-6)) + LOGSPAN) / (2 * LOGSPAN) * (Q - 1)), 0, Q - 1)''')
s = s.replace('''        if not fix_roles:
            gibbs_sweep(t, c, T, ptr, src, prv, nxt, md, role, lead, nleg, dec, S, lam,
                        mu, B, cpar, gpar, pn, mix, hb, rng.uniform(size=N), pendo, -1, np.zeros((64, 3)))
        recompute_S(t, c, dec, nxt, md, S)''', '''        gibbs_sweep(t, c, T, ptr, src, prv, nxt, md, role, lead, nleg, dec, S, lam,
                    mu, B, cpar, gpar, pn, mix, hb, rng.uniform(size=N), pendo, -1, np.zeros((64, 3)))
        _liveness(t, c, dec, nxt, md, S, grp)''')
s = s.replace("        if not nolevel and true_level is None:\n", '        if level == "markov":\n')
s = s.replace("            if fix_kernel or wts[:m2][sel].sum() < 5:", "            if wts[:m2][sel].sum() < 5:")
s = s.replace('''            glo, ghi = (np.log(gamma_known) - 1e-9, np.log(gamma_known) + 1e-9) if gamma_known else (np.log(G_LO), np.log(G_HI))
            x0 = np.log([cpar[j], gamma_known if gamma_known else gpar[j]])
            res = minimize(kernel_negll, x0,
                           args=(lags[:m2][sel], wts[:m2][sel], t[sj], Sc[sj]), method="L-BFGS-B",
                           bounds=[(np.log(C_LO), np.log(C_HI)), (glo, ghi)],''', '''            res = minimize(kernel_negll, np.log([cpar[j], gpar[j]]),
                           args=(lags[:m2][sel], wts[:m2][sel], t[sj], Sc[sj]), method="L-BFGS-B",
                           bounds=[(np.log(C_LO), np.log(C_HI)), (np.log(G_LO), np.log(G_HI))],''')
s = s.replace('''    if os.environ.get("DUMP_STATE"):
        np.savez(os.environ["DUMP_STATE"], role=role, lead=lead, dec=dec, t=t, c=c, pendo=pendo)
''', "")
s = s.replace("from scipy.optimize import minimize", "from scipy.ndimage import gaussian_filter1d\nfrom scipy.optimize import minimize")
main_at = s.index('if __name__ == "__main__":')
s = s[:main_at] + '''def _liveness(t, c, dec, nxt, md, S, grp):
    if grp is None:
        recompute_S(t, c, dec, nxt, md, S)
    else:
        recompute_S(t, c, grp, nxt, MODE_FULL, S)


def answer(est):
    """The output contract: the three keys, values clipped to their ranges."""
    A = np.asarray(est["A"], float)
    A = np.where(A < 1e-6, 0.0, A)
    f = np.clip(np.asarray(est["f"], float), 0.0, 1.0)
    q = np.clip(np.asarray(est["q"], float), 0.0, 1.0)
    return {"branching_matrix": [[float(x) for x in row] for row in A.round(6)],
            "endogenous_fraction": [float(x) for x in f.round(6)],
            "abandoned_share": [float(x) for x in q.round(6)]}


def estimate(data_dir):
    return answer(fit(data_dir))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    out = estimate(args.data_dir)
    with open(args.output, "w") as fh:
        json.dump(out, fh, indent=1)
'''
for bad in ("init_truth", "true_level", "fix_roles", "fix_kernel", "gamma_known", "latent.npz", "truth.json", "nolevel"):
    if bad in s: print("LEFT", bad, [l for l in s.splitlines() if bad in l][:3])
import os
os.makedirs("../../../tasks/task-404488/solution", exist_ok=True)
open("../../../tasks/task-404488/solution/estimate.py", "w", encoding="utf-8", newline="\n").write(s)
print("ok", len(s.splitlines()))

"""Fixed-theta check of the latent move: start from the TRUE unrecorded earthquakes, hold theta at the truth,
run sweeps, and refit the complete-data MLE on each imputed catalogue. A correct sampler keeps these near the
complete-data MLE of the true catalogue; a biased one drifts."""
import sys, time, numpy as np
sys.path.insert(0, "../../../tasks/task-393492/solution"); sys.path.insert(0, "../../../tasks/task-393492/tests")
import estimate as E, generate_data as G
name = sys.argv[1] if len(sys.argv) > 1 else "dataset_1"
spec = G.SPECS[name]; T = G.DAYS; m0 = G.M0; mr = spec["mr"]
t, m, bg = G.simulate(spec)
rec = m >= mr; rt, rm = t[rec], m[rec]
mu, K = G.params(spec); th_true = (mu, K, spec["alpha"], spec["c"], spec["p"])
b = 1.0 / (E.LN10 * (rm.mean() - mr))
def fit_complete(tt, mm, th0, inner=40):
    th, bgp = E.mstep(tt, mm, th0, m0, T, inner)
    return th, bgp
thc, bgpc = fit_complete(t, m, th_true)
print(f"{name}: true n {spec['n']} fbg {bg[rec].mean():.4f}; complete MLE n {thc[1]*b/(b-thc[2]):.4f} fbg {bgpc[rec].mean():.4f} al {thc[2]:.3f}", flush=True)
edges = E.block_edges(rt, T); nblk = edges.size - 1
blo = (np.searchsorted(edges, edges[:-1] - E.H, side="right") - 1).clip(0).astype(np.int64)
bhi = (np.searchsorted(edges, edges[1:] + E.H, side="left") - 1).clip(0, nblk - 1).astype(np.int64)
rstart = np.searchsorted(rt, edges, side="left").astype(np.int64); rstart[-1] = rt.size
cap = 400
lt = np.zeros((nblk, cap)); lm = np.zeros((nblk, cap)); llam = np.ones((nblk, cap)); ln = np.zeros(nblk, np.int64)
ht, hm = t[~rec], m[~rec]
kb = np.searchsorted(edges, ht, side="right") - 1
for k, x, y in zip(kb, ht, hm):
    lt[k, ln[k]] = x; lm[k, ln[k]] = y; ln[k] += 1
nR = rt.size
rng = np.random.default_rng(5)
for sw in range(int(sys.argv[2]) if len(sys.argv) > 2 else 25):
    mu_, K_, al_, c_, p_ = th_true
    at = np.concatenate([rt] + [lt[k, :ln[k]] for k in range(nblk)]); am = np.concatenate([rm] + [lm[k, :ln[k]] for k in range(nblk)])
    o = np.argsort(at, kind="stable"); Z = 1 - (1 + E.H / c_) ** (1 - p_)
    kp = K_ * 10 ** (al_ * (am[o] - m0)) * (p_ - 1) / c_ / Z
    j0, _ = E.windows(at[o]); ls = E.lam_all(at[o], kp, j0, mu_, c_, p_); lam = np.empty_like(ls); lam[o] = ls
    rlam = lam[:nR].copy(); pos = nR
    for k in range(nblk):
        llam[k, :ln[k]] = lam[pos:pos + ln[k]]; pos += ln[k]
    acc = E.sweep(rt, rm, rlam, rstart, edges, blo, bhi, lt, lm, llam, ln, T, mu_, K_, al_, c_, p_, m0, mr, b, int(rng.integers(1, 2**31-1)))
    if sw % 5 == 4:
        at = np.concatenate([rt] + [lt[k, :ln[k]] for k in range(nblk)]); am = np.concatenate([rm] + [lm[k, :ln[k]] for k in range(nblk)])
        isR = np.zeros(at.size, bool); isR[:nR] = True; o = np.argsort(at, kind="stable")
        th, bgp = fit_complete(at[o], am[o], th_true)
        print(f" sweep {sw}: latent {ln.sum()} (true {(~rec).sum()}) acc {acc/nblk:.2f}  imputed-MLE n {th[1]*b/(b-th[2]):.4f} fbg {bgp[isR[o]].mean():.4f} al {th[2]:.3f} mu {th[0]:.3f}", flush=True)

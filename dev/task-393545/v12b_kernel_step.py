"""v1.2.0: kernel step on the observed-data likelihood (support-boundary latency).

The lag-histogram M-step cannot move the latency below lags whose responsibility is already zero, so EM stops with
the latency too high (hidden_1: 2.63 vs 2.25 ms) and credits the earliest evoked spikes to the background (diagonal
-0.067). Replacement: for each presynaptic neuron j maximise over (d_j, tau_j)
    sum_k log(b_k + e_k(d_j, tau_j)) - sum_{l of type j} e_l (sum_i A[i, j]) M_l(d_j, tau_j)
with A, the efficacies, the other kernels and b_k = posterior-mean level x profile (from the current E-step) fixed:
the observed log-likelihood in the kernel parameters, which has no boundary trap (a lag below the latency simply
receives density when the latency moves below it). Nelder-Mead from the current values within the stated-margin
bounds d in [1, 6] ms, tau in [0.3, 30] ms. The refractory loss is left out of this step (approximation)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FUNC = '''@njit(cache=False, parallel=True)
def kernel_obs_obj(dj, tj, jsel, c, kptr, pl, lag, A, cpar, gpar, effl, bk, ca, cb, cn):
    """Negative observed log-likelihood in the kernel parameters of presynaptic neuron jsel (others fixed)."""
    N = c.shape[0]
    terms = np.zeros(N)
    for k in prange(N):
        i = c[k]; v = bk[k]
        for p in range(kptr[k], kptr[k + 1]):
            l = pl[p]; j = c[l]
            if j == jsel:
                v += A[i, j] * effl[l] * gdens(lag[p], dj, tj)
            else:
                v += A[i, j] * effl[l] * gdens(lag[p], cpar[j], gpar[j])
        terms[k] = np.log(max(v, 1e-300))
    colA = 0.0
    for i in range(D):
        colA += A[i, jsel]
    comp = 0.0
    for l in range(N):
        if c[l] == jsel:
            mm = 0.0
            for w in range(cn[l]):
                mm += gcdf(cb[l, w], dj, tj) - gcdf(ca[l, w], dj, tj)
            comp += effl[l] * mm
    return -(terms.sum() - colA * comp)


'''

for rel in ("tasks/task-393545/solution/estimate.py", "dev/task-393545/evidence/variants.py"):
    p = ROOT / rel
    s = p.read_text(encoding="utf-8")
    if "def kernel_obs_obj" not in s:
        a = s.index("@njit(cache=False)\ndef kernel_obj(")
        s = s[:a] + FUNC + s[a:]
    old = s[s.index("            lagmean = np.where(hist[j] > 0"):s.index("            cpar[j], gpar[j] = np.exp(res.x)\n")]
    new = ('            bk = EL[c, step] * phi[c, binidx]          # posterior-mean background intensity at every spike\n'
           '            f_obj = lambda x, j=j, bk=bk: kernel_obs_obj(min(max(np.exp(x[0]), 1.0), 6.0), min(max(np.exp(x[1]), 0.3), 30.0),\n'
           '                                                       j, c, kptr, pl, lag, A, cpar, gpar, effl, bk, ca, cb, cn)\n'
           '            res = minimize(f_obj, np.array([np.log(cpar[j]), np.log(gpar[j])]), method="Nelder-Mead",\n'
           '                           options={"maxiter": 80, "xatol": 1e-4, "fatol": 1e-3})\n'
           '            res.x = np.array([np.log(min(max(np.exp(res.x[0]), 1.0), 6.0)), np.log(min(max(np.exp(res.x[1]), 0.3), 30.0))])\n')
    assert old, rel
    s = s.replace(old, new, 1)
    p.write_text(s, encoding="utf-8", newline="\n")
    print("kernel step replaced in", rel)

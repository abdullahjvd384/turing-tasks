"""v1.2.0: the refractory loss must include the window owner itself as a source (its own self-coupling filter lands
in its own recovery window: with latency 2-4 ms and the relative refractory period to 5 ms this is the dominant
loss); refr_loss started the later-spike loop at k + 1 and missed it (hidden_1: diagonal -0.067, latency biased up).
Also add the refractory loss of the candidate kernel to the observed-likelihood kernel step (refr_loss_j)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FUNC = '''@njit(cache=False, parallel=True)
def refr_loss_j(dj, tj, jsel, t, c, kptr, pl, lag, wend, A, effl):
    """sum over source spikes l of neuron jsel of e_l sum_i A[i, jsel] Lm[l, i] for the candidate kernel (dj, tj)."""
    N = t.shape[0]; out = np.zeros(N); nq = 24
    for k in prange(N):
        i = c[k]; wk = wend[k] - t[k]
        if wk <= 0.0:
            continue
        h = wk / nq; acc = 0.0
        for p in range(kptr[k], kptr[k + 1]):
            l = pl[p]
            if c[l] != jsel:
                continue
            lg = lag[p]
            v = wloss(0.0) * gdens(lg, dj, tj) + wloss(wk) * gdens(lg + wk, dj, tj)
            for q in range(1, nq):
                u = q * h
                v += (4.0 if q % 2 == 1 else 2.0) * wloss(u) * gdens(lg + u, dj, tj)
            acc += A[i, jsel] * effl[l] * v * h / 3.0
        m = k
        while m < N and t[m] < wend[k]:
            if c[m] == jsel:
                off = t[m] - t[k]; span = wk - off
                if span > 0.0:
                    hh = span / nq
                    v = wloss(off) * gdens(0.0, dj, tj) + wloss(wk) * gdens(span, dj, tj)
                    for q in range(1, nq):
                        u = q * hh
                        v += (4.0 if q % 2 == 1 else 2.0) * wloss(off + u) * gdens(u, dj, tj)
                    acc += A[i, jsel] * effl[m] * v * hh / 3.0
            m += 1
        out[k] = acc
    return out.sum()


'''
for rel in ("tasks/task-393545/solution/estimate.py", "dev/task-393545/evidence/variants.py"):
    p = ROOT / rel
    s = p.read_text(encoding="utf-8")
    old = "        m = k + 1\n        while m < N and t[m] < wend[k]:                # later spikes inside the window\n"
    assert old in s, rel
    s = s.replace(old, "        m = k\n        while m < N and t[m] < wend[k]:                # the window owner itself and later spikes inside the window\n")
    if "def refr_loss_j" not in s:
        a = s.index("@njit(cache=False, parallel=True)\ndef kernel_obs_obj(")
        s = s[:a] + FUNC + s[a:]
    old2 = ('            f_obj = lambda x, j=j, bk=bk: kernel_obs_obj(min(max(np.exp(x[0]), 1.0), 6.0), min(max(np.exp(x[1]), 0.3), 30.0),\n'
            '                                                       j, c, kptr, pl, lag, A, cpar, gpar, effl, bk, ca, cb, cn)\n')
    new2 = ('            def f_obj(x, j=j, bk=bk):\n'
            '                dj = min(max(np.exp(x[0]), 1.0), 6.0); tj = min(max(np.exp(x[1]), 0.3), 30.0)\n'
            '                return (kernel_obs_obj(dj, tj, j, c, kptr, pl, lag, A, cpar, gpar, effl, bk, ca, cb, cn)\n'
            '                        - refr_loss_j(dj, tj, j, t, c, kptr, pl, lag, wend, A, effl))\n')
    assert old2 in s, rel
    s = s.replace(old2, new2)
    p.write_text(s, encoding="utf-8", newline="\n")
    print("self-loss fixed in", rel)

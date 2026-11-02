"""v1.2.0: apply the alpha-with-latency transmission filter and the stated refractory recovery to the reference
(tasks/task-393545/solution/estimate.py) and the variants script (dev/task-393545/evidence/variants.py).

Refractoriness (stated): the intensity of neuron i is multiplied by h_i(t) = 0 for 2 ms after its own latest spike,
rising linearly to 1 at 5 ms. Responsibilities and the level posterior are unchanged (h cancels); the compensator
loses (i) for the background, the integral of 1 - h over each spike's recovery window (per-neuron exposure expo2), and
(ii) for every source spike l and target neuron i, the integral of (1 - h_i) A[i, j] e_l g_j over i's recovery windows
(Lm[l, i], from the pair lists, Simpson quadrature). The kernel-shape M-step ignores (ii) (approximation, size in the
calibration). Recovery windows of unrecorded spikes inside artifacts are unknown and ignored (approximation)."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

KERNEL = '''@njit(cache=False)
def gdens(s, cc, gg):
    """Alpha-function transmission filter with latency cc (ms) and time constant gg (ms), truncated at L_CUT."""
    if s < cc or s > L_CUT:
        return 0.0
    x = (L_CUT - cc) / gg
    z = 1.0 - np.exp(-x) * (1.0 + x)
    y = (s - cc) / gg
    return y * np.exp(-y) / (gg * z)


@njit(cache=False)
def gcdf(s, cc, gg):
    if s <= cc:
        return 0.0
    if s >= L_CUT:
        return 1.0
    x = (L_CUT - cc) / gg
    z = 1.0 - np.exp(-x) * (1.0 + x)
    y = (s - cc) / gg
    return (1.0 - np.exp(-y) * (1.0 + y)) / z


@njit(cache=False)
def wloss(u):
    """1 - excitability at time u after the neuron's own latest spike (stated refractory recovery)."""
    if u < REFR:
        return 1.0
    if u < RECOV:
        return 1.0 - (u - REFR) / (RECOV - REFR)
    return 0.0


@njit(cache=False)
def wcum(x):
    """Integral of wloss over [0, x]."""
    if x <= 0.0:
        return 0.0
    if x <= REFR:
        return x
    if x <= RECOV:
        y = x - REFR
        return REFR + y - y * y / (2.0 * (RECOV - REFR))
    return REFR + 0.5 * (RECOV - REFR)


@njit(cache=False)
def recov_windows(t, c, bend):
    """End of each spike's recovery window: min(t + RECOV, the neuron's next spike, the block end)."""
    N = t.shape[0]; wend = np.empty(N); nxt = np.full(D, 1e300)
    for k in range(N - 1, -1, -1):
        j = c[k]
        wend[k] = min(t[k] + RECOV, nxt[j], bend[k])
        nxt[j] = t[k]
    return wend


@njit(cache=False)
def expo_refr(t, c, wend, bstart, expo, nst, dts, bk):
    """Per-neuron background exposure: the recorded exposure of each level step minus the integral of 1 - h over the
    neuron's recovery windows (clipped at zero)."""
    N = t.shape[0]; S = expo.shape[0]
    expo2 = np.empty((D, S))
    for i in range(D):
        expo2[i, :] = expo
    for k in range(N):
        i = c[k]; a = t[k] - bstart[k]; b = wend[k] - bstart[k]
        if b <= a:
            continue
        s0 = int(a // dts); s1 = min(int((b - 1e-9) // dts), nst - 1)
        for s in range(s0, s1 + 1):
            lo = max(a, s * dts); hi = min(b, (s + 1) * dts)
            if hi > lo:
                idx = bk[k] * nst + s
                expo2[i, idx] = max(0.0, expo2[i, idx] - (wcum(hi - a) - wcum(lo - a)))
    return expo2


@njit(cache=False)
def refr_loss(t, c, kptr, pl, lag, wend, cpar, gpar):
    """Lm[l, i] = integral over neuron i's recovery windows of (1 - h_i) g_j(. - t_l), for every source spike l."""
    N = t.shape[0]; Lm = np.zeros((N, D)); nq = 24
    for k in range(N):
        i = c[k]; wk = wend[k] - t[k]
        if wk <= 0.0:
            continue
        h = wk / nq
        for p in range(kptr[k], kptr[k + 1]):          # earlier spikes (lag = t_k - t_l)
            l = pl[p]; j = c[l]; lg = lag[p]
            v = wloss(0.0) * gdens(lg, cpar[j], gpar[j]) + wloss(wk) * gdens(lg + wk, cpar[j], gpar[j])
            for q in range(1, nq):
                u = q * h
                v += (4.0 if q % 2 == 1 else 2.0) * wloss(u) * gdens(lg + u, cpar[j], gpar[j])
            Lm[l, i] += v * h / 3.0
        m = k + 1
        while m < N and t[m] < wend[k]:                # later spikes inside the window
            j = c[m]; off = t[m] - t[k]; span = wk - off
            if span > 0.0:
                hh = span / nq
                v = wloss(off) * gdens(0.0, cpar[j], gpar[j]) + wloss(wk) * gdens(span, cpar[j], gpar[j])
                for q in range(1, nq):
                    u = q * hh
                    v += (4.0 if q % 2 == 1 else 2.0) * wloss(off + u) * gdens(u, cpar[j], gpar[j])
                Lm[m, i] += v * hh / 3.0
            m += 1
    return Lm


'''


def patch(path, is_ref):
    s = path.read_text(encoding="utf-8")
    a = s.index("@njit(cache=False)\ndef gdens(")
    b = s.index("@njit(cache=False)\ndef masses_each(")
    s = s[:a] + KERNEL + s[b:]
    s = s.replace("L_CUT = 100.0", "L_CUT = 100.0\nREFR = 2.0                                       # absolute refractory period (ms), stated\nRECOV = 5.0                                      # excitability back to 1 at 5 ms (linear from 2 ms), stated", 1)
    old_ret = "    return dict(t=t, c=c, binidx=binidx, step=step, expo=expo,"
    assert old_ret in s
    s = s.replace(old_ret,
                  "    _bk = np.searchsorted(op, t, side=\"right\") - 1\n"
                  "    wend = recov_windows(t, c, cl[_bk])\n"
                  "    expo2 = expo_refr(t, c, wend, op[_bk], expo, nst, L / nst, _bk)\n"
                  "    return dict(t=t, c=c, binidx=binidx, step=step, expo=expo, expo2=expo2, wend=wend,", 1)
    first = "    t, c, binidx, step, expo, sbin, nst, nsteps = (P[k] for k in (\"t\", \"c\", \"binidx\", \"step\", \"expo\", \"sbin\", \"nst\", \"nsteps\"))\n"
    assert first in s
    s = s.replace(first, first + "    expo2, wend = P[\"expo2\"], P[\"wend\"]\n", 1)
    s = s.replace("cpar = np.full(D, 3.0); gpar = np.full(D, 0.6)", "cpar = np.full(D, 4.0); gpar = np.full(D, 3.0)  # latency starts at its stated upper bound")
    assert s.count("Ph = phi[i, sbin[o + t]] * expo[o + t]") >= 1
    s = s.replace("Ph = phi[i, sbin[o + t]] * expo[o + t]", "Ph = phi[i, sbin[o + t]] * expo[i, o + t]")
    s = s.replace(", phi, expo, sbin, nst, nsteps, Lq,", ", phi, expo2, sbin, nst, nsteps, Lq,")
    s = s.replace("np.add.at(den[i], sbin, EL[i] * expo)", "np.add.at(den[i], sbin, EL[i] * expo2[i])")
    ml_line = "        ml = masses_each(c, ca, cb, cn, cpar, gpar)\n"
    assert s.count(ml_line) == 2, path
    s = s.replace(ml_line, ml_line + "        mlm = ml[:, None] - refr_loss(t, c, kptr, pl, lag, wend, cpar, gpar)\n")
    s = s.replace("ll -= np.sum(A[:, c].sum(axis=0) * effl * ml)", "ll -= np.sum(effl * (A[:, c].T * mlm).sum(axis=1))")
    pat = re.compile(r"Mj = np\.bincount\(c, weights=effl \* ml, minlength=D\)\n(\s*)A = T / np\.maximum\(Mj\[None, :\], 1e-12\)")
    n_mj = len(pat.findall(s))
    assert n_mj >= 1, path
    s = pat.sub(lambda m: "MjT = np.zeros((D, D)); np.add.at(MjT, c, effl[:, None] * mlm)\n" + m.group(1)
                + "A = T / np.maximum(MjT.T, 1e-12)", s)
    s = s.replace("np.add.at(den, (c, cls), colA[c] * ml)", "np.add.at(den, (c, cls), (A[:, c].T * mlm).sum(axis=1))")
    s = s.replace("bounds=[(np.log(0.05), np.log(300.0)), (np.log(0.05), np.log(5.0))]",
                  "bounds=[(np.log(1.0), np.log(6.0)), (np.log(0.3), np.log(30.0))]")
    if not is_ref:
        s = s.replace("colA[j] * ml[sel]", "(A[:, j][None, :] * mlm[sel]).sum(axis=1)")
        s = s.replace("Tj * np.log(np.sum(ee * ml[sel]))",
                      "Tj * np.log(np.sum(ee * (A[:, j][None, :] * mlm[sel]).sum(axis=1)) / max(A[:, j].sum(), 1e-12))")
    for bad in ("* ml)", "* ml[sel]", "colA[c] * ml"):
        assert bad not in s, (path, bad)
    if is_ref:
        s = s.replace("  * the stated response kernels A[i, j] e g_j(s), g_j a truncated Lomax (power law) on [0, 100] ms with unknown\n"
                      "    (c_j, gamma_j), fitted exactly;",
                      "  * the stated transmission filters A[i, j] e g_j(s), g_j an alpha function with latency on [d_j, 100] ms with\n"
                      "    unknown latency d_j and time constant tau_j, fitted exactly (EM starts the latency at its stated upper bound\n"
                      "    4 ms: a support-boundary parameter can only move towards lags that already carry weight);\n"
                      "  * the stated refractoriness: excitability 0 for 2 ms after a neuron's own spike, linear to 1 at 5 ms; it\n"
                      "    cancels in the responsibilities and the level posterior and enters the compensator exactly (per-neuron\n"
                      "    background exposure, and the evoked mass falling into each neuron's recovery windows, Lm);")
        s = s.replace("(c_j, gamma_j) from a weighted lag histogram;", "(d_j, tau_j) from a weighted lag histogram;")
        s = s.replace("Approximations (sizes measured in solution/evidence/): spikes inside artifacts are not imputed (their evoked\n"
                      "spikes are attributed to recorded parents or the background),",
                      "Approximations (sizes measured in solution/evidence/): spikes inside artifacts are not imputed (their evoked\n"
                      "spikes are attributed to recorded parents or the background, their recovery windows are ignored), the\n"
                      "kernel-shape step ignores the refractory loss,")
    path.write_text(s, encoding="utf-8", newline="\n")
    print("patched", path.name, "A-update sites:", n_mj)


patch(ROOT / "tasks/task-393545/solution/estimate.py", True)
patch(ROOT / "dev/task-393545/evidence/variants.py", False)

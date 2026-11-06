import numpy as np

def scan_max(t, w):
    """largest number of events within any window of length w."""
    j = np.searchsorted(t, t + w, side="left")
    return int((j - np.arange(len(t))).max())

def scan_curve(t, ws):
    return [scan_max(t, w) for w in ws]

def pair_hist(t, umax, bw):
    edges = np.arange(0, umax + bw, bw)
    c = np.zeros(len(edges) - 1)
    hi = np.searchsorted(t, t + umax)
    for i in range(len(t)):
        d = t[i + 1:hi[i]] - t[i]
        if len(d):
            c += np.bincount((d / bw).astype(int), minlength=len(c))[:len(c)]
    return edges, c

def rate_kde(t, T, b, step=30.0):
    from scipy.ndimage import gaussian_filter1d
    n = int(T / step) + 1
    c = np.bincount((t / step).astype(int), minlength=n).astype(float) / step
    return gaussian_filter1d(c, b / step, mode="nearest"), step

def dip_K(t, T, tau, b):
    """K from the pair deficit at lags below tau, normalised by a kernel rate of width b (b=None: global rate)."""
    u0 = 5.0
    hi = np.searchsorted(t, t + tau); lo = np.searchsorted(t, t + u0)
    pairs = float((hi - lo).sum())
    if b is None:
        expct = len(t) * (len(t) / T) * (tau - u0)
    else:
        r, st = rate_kde(t, T, b)
        expct = (r ** 2).sum() * st * (tau - u0)
        # noise-free correction: subtract the kernel self term
        expct -= (r.sum() * st) * (1.0 / (2 * np.sqrt(np.pi) * b)) * (tau - u0)
    g = pairs / expct
    return (1.0 / (1 - g)) if g < 1 else np.inf, g

def peak_K(t, T, tau):
    """K = pooled rate x first peak lag of the pair histogram (location of the own-machine return)."""
    edges, c = pair_hist(t, 4000.0, 20.0)
    from scipy.ndimage import gaussian_filter1d
    s = gaussian_filter1d(c, 3)
    i0 = int(tau / 20) + 1
    P = edges[i0 + int(np.argmax(s[i0:i0 + 120]))] + 10
    return len(t) / T * P, P

"""#381775 v3 prototype: anomalous-exponent inference from single-particle tracking (SPT) data.

Each dataset: N trajectories (2-D), common anomalous exponent alpha (= 2H), particle-specific
generalised diffusion coefficient K_i (lognormal). Underlying free motion: fractional Brownian motion
with E|X(t+s)-X(t)|^2 = 2 d K s^alpha per... (here per coordinate: E[dx^2] = 2 K s^alpha).

Camera: frame interval dt, exposure fraction f (0 < f <= 1). Recorded position of frame j is the
average of the true position over the exposure window [j dt, j dt + f dt] (motion blur), plus
Gaussian localisation noise with s.d. sigma (per coordinate).

Nuisances (switchable, form unknown to the analyst):
  confine : harmonic confinement, OU-type mean reversion of the fBm (fOU, rate lam per second)
  drift   : smooth deterministic flow field v(t) common to the dataset (random Fourier modes)
  bleach  : localisation noise s.d. growing along each trajectory, sigma_j = sigma0 * exp(j / tau_b)
  blink   : missing frames (each frame missing w.p. p_miss, independently)
Truth: alpha (by construction).
"""
import numpy as np
from scipy.signal import lfilter

SUB = 20               # sub-frame steps per frame interval (for blur integration)


def fgn(n, H, rng):
    k = np.arange(n + 1)
    g = 0.5 * ((k + 1.0) ** (2 * H) - 2 * k ** (2.0 * H) + np.abs(k - 1.0) ** (2 * H))
    c = np.concatenate([g, g[-2:0:-1]])
    lam = np.fft.fft(c).real
    lam[lam < 0] = 0
    m = len(c)
    w = rng.normal(size=m) + 1j * rng.normal(size=m)
    return np.fft.fft(np.sqrt(lam / m) * w).real[:n]


def stage_drift(rng, n_movie, dt, amp, period):
    """Common smooth stage-drift path (x, y) in absolute frame time, sampled at sub-frame resolution."""
    t = np.arange((n_movie + 1) * SUB) * dt / SUB
    out = []
    for _ in range(2):
        path = np.zeros_like(t)
        for k in range(1, 4):                          # a few random smooth modes
            path += amp * period / k * np.sin(2 * np.pi * k * t / period + rng.uniform(0, 2 * np.pi))
        out.append(path - path[0])
    return out


def trajectory(rng, n_frames, alpha, K, dt, f, sigma0, start=0, drift_path=None, confine=None, bleach=None, blink=None):
    """One 2-D trajectory starting at movie frame `start`: returns (absolute frame indices kept, x, y)."""
    H = alpha / 2
    n = (n_frames + 1) * SUB
    h = dt / SUB
    out = []
    for _coord in range(2):
        if confine:                                             # burn-in of 6 relaxation times -> stationary start
            nb = int(6 / confine["lam"] / h)
            inc = fgn(n + nb, H, rng) * np.sqrt(2 * K) * h ** H  # E[inc^2] = 2 K h^alpha
            x = lfilter([1.0], [1.0, -np.exp(-confine["lam"] * h)], inc)[nb:]
        else:
            inc = fgn(n, H, rng) * np.sqrt(2 * K) * h ** H
            x = np.cumsum(inc)
        x = x - x[0]
        if drift_path is not None:
            x = x + drift_path[_coord][start * SUB: start * SUB + n]
        frames = x[: n_frames * SUB].reshape(n_frames, SUB)
        ns = max(1, int(round(f * SUB)))
        blurred = frames[:, :ns].mean(axis=1)                    # exposure window at the start of each frame
        j = np.arange(n_frames)
        sig = sigma0 * (np.exp(j / bleach["tau"]) if bleach else 1.0)
        out.append(blurred + sig * rng.normal(size=n_frames))
    keep = np.ones(n_frames, bool) if not blink else rng.uniform(size=n_frames) >= blink["p"]
    keep[0] = True
    idx = np.nonzero(keep)[0]
    return idx + start, out[0][idx], out[1][idx]


def dataset(rng, alpha, N=300, n_frames=(40, 200), n_movie=400, dt=0.02, f=0.8, K_med=0.05, K_sd=0.5, sigma0=0.03,
            drift=None, **nuis):
    """N trajectories from one movie of n_movie frames (common stage drift if `drift`)."""
    dp = stage_drift(rng, n_movie + n_frames[1], dt, drift["amp"], drift["period"]) if drift else None
    trajs = []
    for i in range(N):
        nf = int(rng.integers(n_frames[0], n_frames[1] + 1))
        start = int(rng.integers(0, n_movie - nf + 1)) if n_movie > nf else 0
        K = K_med * np.exp(K_sd * rng.normal())
        trajs.append((i,) + trajectory(rng, nf, alpha, K, dt, f, sigma0, start=start, drift_path=dp, **nuis))
    return trajs

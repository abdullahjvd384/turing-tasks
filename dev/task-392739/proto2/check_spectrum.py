import numpy as np
from sim import simulate
from whittle import counts
A = np.array([[0.35, 0.20], [0.25, 0.30]]); mu = np.array([1.0, 1.5]); T, gs, gm, dt = 1095.0, 3.0, 6.0, 0.5; K = 2
Is = 0
for seed in range(1, 9):
    tim, typ, _ = simulate(seed, A, mu, 1.0, 0.0, T, gs, gm, "const")
    N = counts(tim, typ, K, T, dt); n = len(N); d = np.fft.rfft(N - N.mean(0), axis=0)[1:]
    Is = Is + np.einsum("fi,fj->fij", d, d.conj()) / n
Is /= 8
w = 2 * np.pi * np.arange(1, len(d) + 1) / n; v = w / dt
gh = (1 + 1j * v * gm / gs) ** (-gs); sinc2 = np.sinc(w / (2 * np.pi)) ** 2
Lam = np.linalg.solve(np.eye(K) - A, mu)
H = np.linalg.inv(np.eye(K)[None] - A[None] * gh[:, None, None])
F = np.einsum("fik,k,fjk->fij", H, Lam, H.conj())
f = (F - np.diag(Lam)[None]) * dt * sinc2[:, None, None] + np.diag(Lam)[None] * dt
for lo, hi in ((0, 20), (20, 60), (60, 200), (200, 600), (600, 1094)):
    r = (Is[lo:hi, 0, 0].real.mean() / f[lo:hi, 0, 0].real.mean(), Is[lo:hi, 1, 1].real.mean() / f[lo:hi, 1, 1].real.mean(),
         Is[lo:hi, 0, 1].real.mean() / f[lo:hi, 0, 1].real.mean())
    print(f"freq idx {lo}-{hi} (period {2*np.pi/v[hi-1]:.1f}-{2*np.pi/v[lo]:.1f} d): periodogram/model = {np.round(r,3)}")
print("mean rate obs", N.mean(0) / dt, "model", Lam)
for lo, hi in ((20, 60), (60, 200), (200, 400)):
    print(f"idx {lo}-{hi}: Im periodogram {Is[lo:hi,0,1].imag.mean():+.4f}  Im model {f[lo:hi,0,1].imag.mean():+.4f}  "
          f"Re periodogram {Is[lo:hi,0,1].real.mean():+.4f}  Re model {f[lo:hi,0,1].real.mean():+.4f}  "
          f"Im model(conj) {f[lo:hi,1,0].imag.mean():+.4f}")

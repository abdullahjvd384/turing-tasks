"""Kill-fast probe for candidate C2 (preferential sampling, exceedance-area target).

Gaussian field S on the unit square (Matern-like via FFT), sites drawn with intensity exp(beta*S),
noisy measurements Y = S + e.  Target: fraction of the area with S > u.  Generic attacks:
naive site fraction, Voronoi (cell) declustered fraction, simple kriging with declustered mean.
"""
import numpy as np, sys
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
G = 128
def field(rho):
    kx = np.fft.fftfreq(G)[:, None]; ky = np.fft.fftfreq(G)[None, :]
    k2 = kx**2 + ky**2
    spec = (1 + (2*np.pi*rho)**2 * k2 * G**2 / G**2 * G**2 / G**2) ** -2.0
    spec = (1.0 + k2 * (2*np.pi*rho*G)**2) ** -2.0
    z = np.fft.ifft2(np.fft.fft2(rng.standard_normal((G, G))) * np.sqrt(spec)).real
    return (z - z.mean()) / z.std()
xs = (np.arange(G) + 0.5) / G
X, Yg = np.meshgrid(xs, xs, indexing="ij")
for rho in (0.05, 0.1):
    for beta in (1.0, 2.0):
        res = []
        for rep in range(6):
            S = field(rho)
            u = 1.0
            truth = (S > u).mean()
            n = 150
            w = np.exp(beta * S).ravel(); w /= w.sum()
            idx = rng.choice(G*G, size=n, replace=False, p=w)
            sx, sy = X.ravel()[idx], Yg.ravel()[idx]
            y = S.ravel()[idx] + 0.1 * rng.standard_normal(n)
            naive = (y > u).mean()
            # Voronoi declustering on the grid
            d2 = (X.ravel()[:, None] - sx[None])**2 + (Yg.ravel()[:, None] - sy[None])**2
            near = d2.argmin(1)
            wv = np.bincount(near, minlength=n) / (G*G)
            decl = (wv * (y > u)).sum()
            # simple kriging with exponential cov fitted crudely (use true range), declustered mean
            m = (wv * y).sum()
            from scipy.spatial.distance import cdist
            P = np.c_[sx, sy]
            C = np.exp(-cdist(P, P) / rho) + 0.01 * np.eye(n)
            c0 = np.exp(-np.sqrt(d2) / rho)
            lam = np.linalg.solve(C, c0.T).T
            pred = m + lam @ (y - m)
            var = np.clip(1 - np.einsum("ij,ij->i", lam, c0), 1e-6, None)
            from scipy.stats import norm
            krig = norm.sf((u - pred) / np.sqrt(var)).mean()
            res.append((truth, naive - truth, decl - truth, krig - truth))
        r = np.array(res)
        print(f"rho {rho} beta {beta}: truth {r[:,0].mean():.3f}  err naive {r[:,1].mean():+.3f}  "
              f"voronoi {r[:,2].mean():+.3f} (sd {r[:,2].std():.3f})  krig-decl {r[:,3].mean():+.3f} (sd {r[:,3].std():.3f})")

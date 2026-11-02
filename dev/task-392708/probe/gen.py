"""Probe generator: inhomogeneous soft-core Gibbs process (competition) with a patch-mosaic habitat.

Papangelou intensity  lambda(u | x) = beta * H(u) * prod_k phi(|u - x_k|)
  phi(r) = 0 for r < h;  log phi(r) = theta * (1 - (r/R)^2)^2 for h <= r < R;  1 beyond.
H: Poisson-Voronoi mosaic (seed density 1/cell_area), lognormal levels with mean 1, zero on rock discs; rasterised
at RES m. Simulated by spatial birth-death Metropolis-Hastings (Geyer & Moller 1994) on the plot dilated by BUF m.
"""
import numpy as np
from numba import njit

RES = 0.25


def mosaic(rng, W, H_, buf, cell_area, lsd, rock_frac, rock_r):
    """Raster of H on [-buf, W+buf] x [-buf, H_+buf] and the rock discs."""
    X0, Y0 = -buf, -buf
    nx, ny = int(round((W + 2 * buf) / RES)), int(round((H_ + 2 * buf) / RES))
    ext = 3 * np.sqrt(cell_area)
    area = (W + 2 * buf + 2 * ext) * (H_ + 2 * buf + 2 * ext)
    ns = rng.poisson(area / cell_area)
    sx = rng.uniform(X0 - ext, W + buf + ext, ns)
    sy = rng.uniform(Y0 - ext, H_ + buf + ext, ns)
    lev = np.exp(lsd * rng.normal(size=ns) - 0.5 * lsd * lsd)
    from scipy.spatial import cKDTree
    gx = X0 + (np.arange(nx) + 0.5) * RES
    gy = Y0 + (np.arange(ny) + 0.5) * RES
    GX, GY = np.meshgrid(gx, gy, indexing="ij")
    _, idx = cKDTree(np.c_[sx, sy]).query(np.c_[GX.ravel(), GY.ravel()])
    Hr = lev[idx].reshape(nx, ny)
    # rock discs inside the plot (no trees): total area ~ rock_frac of the plot
    rocks = []
    target = rock_frac * W * H_
    tot = 0.0
    while tot < target:
        r = rng.uniform(*rock_r)
        cx, cy = rng.uniform(r, W - r), rng.uniform(r, H_ - r)
        rocks.append((cx, cy, r))
        tot += np.pi * r * r
    for cx, cy, r in rocks:
        Hr[(GX - cx) ** 2 + (GY - cy) ** 2 < r * r] = 0.0
    return Hr, (X0, Y0), np.asarray(rocks)


@njit(cache=False)
def _phi_log(d, h, R, theta):
    if d < h:
        return -1e300
    if d >= R:
        return 0.0
    return theta


@njit(cache=False)
def birth_death(Hr, X0, Y0, res, beta, h, R, theta, nsteps, seed, cap):
    np.random.seed(seed)
    nx, ny = Hr.shape
    Wx, Wy = nx * res, ny * res
    area = Wx * Wy
    cs = R
    ncx, ncy = int(Wx / cs) + 1, int(Wy / cs) + 1
    K = 96
    cell = -np.ones((ncx, ncy, K), np.int64)
    ccount = np.zeros((ncx, ncy), np.int64)
    px = np.zeros(cap); py = np.zeros(cap); pc = np.zeros(cap, np.int64)  # pc = slot in its cell
    n = 0
    Hmax = Hr.max()
    for step in range(nsteps):
        if np.random.random() < 0.5:
            ux = np.random.random() * Wx; uy = np.random.random() * Wy
            hv = Hr[min(int(ux / res), nx - 1), min(int(uy / res), ny - 1)]
            if hv <= 0.0:
                continue
            cx, cy = int(ux / cs), int(uy / cs)
            lg = 0.0
            for ax in range(max(cx - 1, 0), min(cx + 2, ncx)):
                for ay in range(max(cy - 1, 0), min(cy + 2, ncy)):
                    for q in range(ccount[ax, ay]):
                        k = cell[ax, ay, q]
                        d = np.sqrt((px[k] - ux) ** 2 + (py[k] - uy) ** 2)
                        lg += _phi_log(d, h, R, theta)
            if lg < -1e200:
                continue
            ratio = beta * hv * np.exp(lg) * area / (n + 1)
            if np.random.random() < ratio and ccount[cx, cy] < K and n < cap:
                px[n] = ux; py[n] = uy
                cell[cx, cy, ccount[cx, cy]] = n; pc[n] = ccount[cx, cy]; ccount[cx, cy] += 1
                n += 1
        else:
            if n == 0:
                continue
            i = np.random.randint(n)
            ux, uy = px[i], py[i]
            hv = Hr[min(int(ux / res), nx - 1), min(int(uy / res), ny - 1)]
            cx, cy = int(ux / cs), int(uy / cs)
            lg = 0.0
            for ax in range(max(cx - 1, 0), min(cx + 2, ncx)):
                for ay in range(max(cy - 1, 0), min(cy + 2, ncy)):
                    for q in range(ccount[ax, ay]):
                        k = cell[ax, ay, q]
                        if k == i:
                            continue
                        d = np.sqrt((px[k] - ux) ** 2 + (py[k] - uy) ** 2)
                        lg += _phi_log(d, h, R, theta)
            ratio = n / (beta * hv * np.exp(lg) * area)
            if np.random.random() < ratio:
                # remove i from its cell
                s = pc[i]
                last = cell[cx, cy, ccount[cx, cy] - 1]
                cell[cx, cy, s] = last; pc[last] = s
                ccount[cx, cy] -= 1
                cell[cx, cy, ccount[cx, cy]] = -1
                # move point n-1 into slot i
                j = n - 1
                if j != i:
                    jx, jy = int(px[j] / cs), int(py[j] / cs)
                    sj = pc[j]
                    cell[jx, jy, sj] = i
                    px[i] = px[j]; py[i] = py[j]; pc[i] = sj
                n -= 1
    return px[:n] + X0, py[:n] + Y0


def simulate(spec, seed, sweeps=400):
    rng = np.random.default_rng(seed)
    W, H_, buf = spec["W"], spec["H"], spec["buf"]
    Hr, (X0, Y0), rocks = mosaic(rng, W, H_, buf, spec["cell_area"], spec["lsd"], spec["rock_frac"], (8, 18))
    exp_n = spec["beta"] * Hr.mean() * Hr.size * RES * RES
    x, y = birth_death(Hr, X0, Y0, RES, spec["beta"], spec["h"], spec["R"], spec["theta"],
                       int(sweeps * exp_n), seed, int(3 * exp_n) + 1000)
    # unsurveyed rectangles inside the plot
    uns = []
    tot = 0.0
    if spec.get("quad_frac"):
        nqx, nqy = int(W // 20), int(H_ // 20)
        pick = rng.permutation(nqx * nqy)[:int(round(spec["quad_frac"] * nqx * nqy))]
        for p in pick:
            qx, qy = divmod(int(p), nqy)
            uns.append((20.0 * qx, 20.0 * qy, 20.0 * qx + 20, 20.0 * qy + 20))
        tot = np.inf
    while tot < spec["uns_frac"] * W * H_:
        a, b = 20.0 * rng.integers(1, 3), 20.0 * rng.integers(1, 3)
        x0, y0 = 20.0 * rng.integers(0, int((W - a) / 20) + 1), 20.0 * rng.integers(0, int((H_ - b) / 20) + 1)
        uns.append((x0, y0, x0 + a, y0 + b)); tot += a * b
    uns = np.asarray(uns)
    inplot = (x >= 0) & (x < W) & (y >= 0) & (y < H_)
    hid = np.zeros(len(x), bool)
    for x0, y0, x1, y1 in uns:
        hid |= (x >= x0) & (x < x1) & (y >= y0) & (y < y1)
    rec = inplot & ~hid
    # surveyed mask on the raster: in plot, not unsurveyed (rock has H = 0)
    nx, ny = Hr.shape
    gx = X0 + (np.arange(nx) + 0.5) * RES; gy = Y0 + (np.arange(ny) + 0.5) * RES
    GX, GY = np.meshgrid(gx, gy, indexing="ij")
    S = (GX >= 0) & (GX < W) & (GY >= 0) & (GY < H_)
    for x0, y0, x1, y1 in uns:
        S &= ~((GX >= x0) & (GX < x1) & (GY >= y0) & (GY < y1))
    Lam = spec["beta"] * Hr[S].sum() * RES * RES
    nrec = int(rec.sum())
    return dict(x=x[rec], y=y[rec], xall=x, yall=y, rocks=rocks, uns=uns, Hr=Hr, X0=X0, Y0=Y0,
                Lam=Lam, q=1 - nrec / Lam, n=nrec)

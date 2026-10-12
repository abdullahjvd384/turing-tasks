"""Synthetic contaminated-site surveys for preferential-sampling-site-mean (TB-Science #381775).

Site: the square [0, 10] x [0, 10] km.
Field (natural log of the contaminant concentration, mg/kg): F(x) = mu + S(x), S a zero-mean stationary
Gaussian field with Matern covariance of smoothness 1, C(h) = sig2 (h/phi) K_1(h/phi), simulated
exactly on a 200 x 200 grid of cells by circulant embedding.
Sample locations: inhomogeneous Poisson process with log-intensity alpha + beta S(x) + gamma d(x), where
d is the distance to the nearest road (km); counts are drawn per fine cell and placed uniformly in it.
alpha is set so that the expected number of samples given the field is n_target.
Values: Y_i = F(x_i) + N(0, tau^2), rounded to 3 decimals.
Action level (log scale) of the site: mu + c sqrt(sig2), rounded to 2 decimals, written to site.json.
Ground truth, known by construction from the 200 x 200 cells:
  site_mean    the average of F over the site
  exceed_frac  the fraction of the site area where F exceeds the action level

usage: python generate_data.py [repo_root]
  writes tasks/task-381775/environment/data/site_{1,2,3}/{samples,roads}.csv, site.json  (dev, shipped)
         tasks/task-381775/tests/data/hidden_{1..6}/hidden_{samples,roads}.csv, hidden_site.json (hidden)
         tasks/task-381775/tests/data/ground_truth.json
         dev/task-381775/provenance/truth_all.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import kv

L = 10.0
G = 200


def matern1(h, sig2, phi):
    h = np.asarray(h, float)
    out = np.full(h.shape, sig2)
    pos = h > 0
    r = h[pos] / phi
    out[pos] = sig2 * r * kv(1.0, r)
    return out


def field(rng, sig2, phi):
    """exact stationary field on the G x G cell centres by circulant embedding; the torus is enlarged
    (2G, 3G, 4G cells per side) until the embedding is positive semi-definite."""
    d = L / G
    for M in (2 * G, 3 * G, 4 * G):
        k = np.arange(M)
        k = np.minimum(k, M - k) * d
        hx, hy = np.meshgrid(k, k, indexing="ij")
        lam = np.fft.fft2(matern1(np.hypot(hx, hy), sig2, phi)).real
        if lam.min() >= -1e-10 * lam.max():
            break
    else:
        raise RuntimeError("circulant embedding not positive semi-definite")
    lam = np.maximum(lam, 0.0)
    z = rng.normal(size=(M, M)) + 1j * rng.normal(size=(M, M))
    return np.fft.fft2(np.sqrt(lam / (M * M)) * z).real[:G, :G]


def road_distance(P, roads):
    best = np.full(P.shape[0], np.inf)
    for R in roads:
        for a, b in zip(R[:-1], R[1:]):
            ab = b - a
            t = np.clip(((P - a) @ ab) / (ab @ ab), 0.0, 1.0)
            best = np.minimum(best, np.hypot(*(P - (a + t[:, None] * ab)).T))
    return best


def random_roads(rng, k):
    """k roads, each crossing the site between two edge points with one interior bend."""
    def edge_pt():
        side, u = rng.integers(4), rng.uniform(0, L)
        return np.array([[0, u], [L, u], [u, 0], [u, L]][side], float)
    roads = []
    for _ in range(k):
        a, b = edge_pt(), edge_pt()
        while np.hypot(*(a - b)) < 0.5 * L:
            b = edge_pt()
        mid = np.clip(0.5 * (a + b) + rng.normal(0, 0.12 * L, 2), 0.5, L - 0.5)
        roads.append(np.round(np.array([a, mid, b]), 3))
    return roads


def simulate(spec):
    rng = np.random.default_rng(spec["seed"])
    S = field(rng, spec["sig2"], spec["phi"])
    d = L / G
    g = (np.arange(G) + 0.5) * d
    gx, gy = np.meshgrid(g, g, indexing="ij")
    roads = random_roads(rng, spec["nroads"])
    dist = road_distance(np.c_[gx.ravel(), gy.ravel()], roads).reshape(G, G)
    H = np.zeros((G, G))
    if spec.get("hs_amp", 0.0):
        # an unrecorded second source: one localised hotspot added to the field but NOT targeted by the
        # sampling (the intensity depends on S only). Elliptical, with a flat-topped profile.
        c = rng.uniform(2.0, 8.0, 2)
        ang = rng.uniform(0, np.pi)
        ca, sa = np.cos(ang), np.sin(ang)
        u = ((gx - c[0]) * ca + (gy - c[1]) * sa) / spec["hs_r"]
        w_ = (-(gx - c[0]) * sa + (gy - c[1]) * ca) / (spec["hs_r"] * spec.get("hs_aspect", 1.0))
        H = spec["hs_amp"] * np.exp(-0.5 * (u * u + w_ * w_) ** spec.get("hs_power", 1.0))
    eta = spec["beta"] * S + spec["gamma"] * dist
    if spec.get("n_parcels", 0):
        # access: the site is divided into land parcels (Voronoi cells of random seed points); each parcel
        # has its own sampling-effort level (log scale, N(0, access_sd^2)), and n_closed parcels could not
        # be sampled at all. Independent of the contamination field.
        seeds = rng.uniform(0, L, (spec["n_parcels"], 2))
        lab = np.argmin(((np.c_[gx.ravel(), gy.ravel()][:, None, :] - seeds[None, :, :]) ** 2).sum(-1), 1)
        lev = rng.normal(0.0, spec["access_sd"], spec["n_parcels"])
        lev[rng.choice(spec["n_parcels"], spec["n_closed"], replace=False)] = -np.inf
        eta = eta + lev[lab].reshape(G, G)
    open_ = np.isfinite(eta)
    alpha = np.log(spec["n_target"] / L ** 2) - np.log(np.mean(np.where(open_, np.exp(np.where(open_, eta, 0.0)), 0.0)))
    cnt = rng.poisson(np.exp(alpha + eta) * d * d)
    ii, jj = np.nonzero(cnt)
    rep = cnt[ii, jj]
    ii, jj = np.repeat(ii, rep), np.repeat(jj, rep)
    x = np.round((ii + rng.uniform(size=ii.size)) * d, 4)
    y = np.round((jj + rng.uniform(size=jj.size)) * d, 4)
    val = spec["mu"] + S[ii, jj] + H[ii, jj] + spec["tau"] * rng.normal(size=ii.size)
    order = rng.permutation(val.size)                    # file order carries no information
    x, y, val = x[order], y[order], np.round(val[order], 3)
    level = round(spec["mu"] + spec["c_level"] * np.sqrt(spec["sig2"]), 2)
    F = spec["mu"] + S + H
    return dict(x=x, y=y, val=val, roads=roads, level=level, alpha=float(alpha),
                truth=float(F.mean()), exceed=float((F > level).mean()))


def write(folder, sim, prefix=""):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{prefix}samples.csv", "w", newline="\n", encoding="utf-8") as fh:
        fh.write("sample_id,x_km,y_km,log_conc\n")
        for k, (x, y, v) in enumerate(zip(sim["x"], sim["y"], sim["val"]), 1):
            fh.write(f"{k},{x:.4f},{y:.4f},{v:.3f}\n")
    with open(folder / f"{prefix}roads.csv", "w", newline="\n", encoding="utf-8") as fh:
        fh.write("road_id,vertex,x_km,y_km\n")
        for r, R in enumerate(sim["roads"], 1):
            for k, (x, y) in enumerate(R, 1):
                fh.write(f"{r},{k},{x:.3f},{y:.3f}\n")
    with open(folder / f"{prefix}site.json", "w", newline="\n", encoding="utf-8") as fh:
        json.dump({"log_action_level": sim["level"]}, fh)
        fh.write("\n")


# dataset specifications: field (mu, sig2, phi), sampling (beta, n_target, roads, gamma), noise (tau),
# action level mu + c_level * sqrt(sig2)
SPECS = {
    # development sites (shipped without truth)
    "dev/site_1": dict(seed=8101, mu=4.0, sig2=0.9, phi=0.55, beta=1.4, tau=0.25, n_target=1400, nroads=2, gamma=-0.5, c_level=0.8),
    "dev/site_2": dict(seed=8102, mu=3.4, sig2=1.2, phi=0.4, beta=1.0, tau=0.20, n_target=1600, nroads=3, gamma=-0.8, c_level=1.0),
    "dev/site_3": dict(seed=8103, mu=4.6, sig2=0.7, phi=0.5, beta=1.9, tau=0.30, n_target=1300, nroads=2, gamma=-0.4, c_level=0.6),
    # hidden grading sites (verifier image only)
    "hidden/hidden_1": dict(seed=8201, mu=4.2, sig2=1.0, phi=0.45, beta=1.5, tau=0.20, n_target=1500, nroads=3, gamma=-0.6, c_level=0.85),
    "hidden/hidden_2": dict(seed=8202, mu=3.6, sig2=0.6, phi=0.35, beta=2.0, tau=0.15, n_target=1800, nroads=2, gamma=-0.4, c_level=0.5),
    "hidden/hidden_3": dict(seed=8203, mu=4.8, sig2=1.2, phi=0.6, beta=0.9, tau=0.30, n_target=1200, nroads=4, gamma=-0.9, c_level=1.1),
    "hidden/hidden_4": dict(seed=8204, mu=3.1, sig2=0.8, phi=0.5, beta=1.2, tau=0.25, n_target=1700, nroads=3, gamma=-0.5, c_level=0.7),
    "hidden/hidden_5": dict(seed=8205, mu=4.5, sig2=1.0, phi=0.4, beta=1.5, tau=0.20, n_target=1500, nroads=1, gamma=-0.7, c_level=0.95),
    "hidden/hidden_6": dict(seed=8206, mu=3.9, sig2=1.4, phi=0.55, beta=1.0, tau=0.20, n_target=1400, nroads=3, gamma=-0.3, c_level=0.6),
}


def main(root):
    root = Path(root)
    task = root / "tasks" / "task-381775"
    dev = root / "dev" / "task-381775"
    hidden_truth, all_truth = {}, {}
    for name, spec in SPECS.items():
        sim = simulate(spec)
        kind, ds = name.split("/")
        rec = {"site_mean": sim["truth"], "exceed_frac": sim["exceed"], "log_action_level": sim["level"],
               "n": int(sim["x"].size), "spec": spec}
        if kind == "dev":
            write(task / "environment" / "data" / ds, sim)
        else:
            write(task / "tests" / "data" / ds, sim, prefix="hidden_")
            hidden_truth[ds] = {"site_mean": sim["truth"], "exceed_frac": sim["exceed"]}
        all_truth[name] = rec
        print(f"{name:16s} site_mean={sim['truth']:.3f} exceed_frac={sim['exceed']:.3f} level={sim['level']} "
              f"n={rec['n']} sample mean={sim['val'].mean():.3f} sample exceed={(sim['val'] > sim['level']).mean():.3f}",
              flush=True)
    (task / "tests" / "data" / "ground_truth.json").write_text(json.dumps(hidden_truth, indent=1), encoding="utf-8")
    (dev / "provenance" / "truth_all.json").write_text(json.dumps(all_truth, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[3])

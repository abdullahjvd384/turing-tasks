"""facts.txt: every stated restriction checked on every generated dataset (development and hidden), from the
generator's own parameters (tests/generate_data.py), plus the exact standardized third and fourth cumulants of
every source (analytic, from its family, blur and parameters).

usage: python make_facts.py      (writes facts.txt next to this script)"""
import sys
from pathlib import Path

import numpy as np
from scipy import optimize, special, stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tests"))
import generate_data as G  # noqa: E402

x = np.linspace(-40, 40, 2 ** 17)
dx = x[1] - x[0]


def base_law(kind, par):
    """(density on the grid or None, list of atoms (value, probability)) of the unit-variance base law."""
    if kind == "bpsk":
        return None, [(-1.0, .5), (1.0, .5)]
    if kind == "pam4":
        return None, [(v / np.sqrt(5), .25) for v in (-3, -1, 1, 3)]
    if kind == "zkmix":
        c, tau = G.zkmix_shape(par["w"], par["nu"])
        return (1 - par["w"]) * stats.t(par["nu"], scale=tau).pdf(x), [(-c, par["w"] / 2), (c, par["w"] / 2)]
    if kind == "skew0":
        p = (1 - np.sqrt(1 / 3)) / 2
        return None, [(np.sqrt((1 - p) / p), p), (-np.sqrt(p / (1 - p)), 1 - p)]
    if kind == "uniform":
        return stats.uniform(-np.sqrt(3), 2 * np.sqrt(3)).pdf(x), []
    if kind == "arcsine":
        f = np.zeros_like(x)
        m = np.abs(x) < np.sqrt(2) - dx
        f[m] = 1 / (np.pi * np.sqrt(2 - x[m] ** 2))
        return f / (f.sum() * dx), []
    if kind == "laplace":
        return stats.laplace(scale=1 / np.sqrt(2)).pdf(x), []
    if kind == "gamma":
        k = par["k"]
        return stats.gamma(k, loc=-np.sqrt(k), scale=1 / np.sqrt(k)).pdf(x), []
    if kind == "sparse":
        q = par["q"]
        return q * stats.norm(scale=1 / np.sqrt(q)).pdf(x), [(0.0, 1 - q)]
    if kind == "impulsive":
        q, nu = par["q"], par["nu"]
        return q * stats.t(nu, scale=1 / np.sqrt(q * nu / (nu - 2))).pdf(x), [(0.0, 1 - q)]
    raise ValueError(kind)


def cdf(par):
    """Distribution function of sqrt(1 - b^2) * base + b * Z on the grid (scale omitted: KS is scale-free)."""
    f, atoms = base_law(par["kind"], par)
    b = par["blur"]
    a = np.sqrt(1 - b * b)
    F = np.zeros_like(x)
    if f is not None:
        fa = np.interp(x / a, x, f) / a
        if b > 0:
            k = stats.norm(scale=b).pdf(x)
            fa = np.real(np.fft.ifft(np.fft.fft(fa) * np.fft.fft(np.fft.ifftshift(k)))) * dx
        F += np.cumsum(fa) * dx
    for v, p in atoms:
        F += p * (stats.norm(a * v, b).cdf(x) if b > 0 else (x >= a * v))
    return F


def ks_to_gaussian(F):
    """min over (mean, sd) of sup_y |F(y) - Phi((y - mean) / sd)|, both one-sided limits at atoms."""
    Fm = np.concatenate([[0.0], F[:-1]])

    def dist(p):
        Gc = stats.norm(p[0], np.exp(p[1])).cdf(x)
        return max(np.max(np.abs(F - Gc)), np.max(np.abs(Fm - Gc)))
    return min(optimize.minimize(dist, [m, l], method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-9}).fun
               for m in (-0.2, 0.0, 0.2) for l in (-0.3, 0.0, 0.2))


THETA = np.linspace(0.0, 1.5, 3001)       # theta * sigma on the stated band |theta| <= 1.5 / sigma


def _t_chf(nu, u):
    """Characteristic function of Student t(nu) at u."""
    z = np.sqrt(nu) * np.abs(u)
    out = np.ones_like(z)
    m = z > 1e-12
    out[m] = special.kv(nu / 2, z[m]) * z[m] ** (nu / 2) / (special.gamma(nu / 2) * 2 ** (nu / 2 - 1))
    return out


def _base_chf(kind, u, par):
    """Exact characteristic function of the unit-variance, mean-zero base law at u."""
    if kind == "bpsk":
        return np.cos(u)
    if kind == "pam4":
        return (np.cos(u / np.sqrt(5)) + np.cos(3 * u / np.sqrt(5))) / 2
    if kind == "uniform":
        return np.sinc(np.sqrt(3) * u / np.pi)
    if kind == "arcsine":
        return special.j0(np.sqrt(2) * u)
    if kind == "laplace":
        return 1 / (1 + u * u / 2)
    if kind == "sparse":
        return (1 - par["q"]) + par["q"] * np.exp(-u * u / (2 * par["q"]))
    if kind == "impulsive":
        q, nu = par["q"], par["nu"]
        return (1 - q) + q * _t_chf(nu, u / np.sqrt(q * nu / (nu - 2)))
    if kind == "gamma":
        k = par["k"]
        return np.exp(-1j * u * np.sqrt(k)) * (1 - 1j * u / np.sqrt(k)) ** (-k)
    if kind == "skew0":
        p = (1 - np.sqrt(1 / 3)) / 2
        return p * np.exp(1j * u * np.sqrt((1 - p) / p)) + (1 - p) * np.exp(-1j * u * np.sqrt(p / (1 - p)))
    if kind == "zkmix":
        c, tau = G.zkmix_shape(par["w"], par["nu"])
        return par["w"] * np.cos(c * u) + (1 - par["w"]) * _t_chf(par["nu"], tau * u)
    raise ValueError(kind)


def chf_deviation(par):
    """The stated non-Gaussianity: max over |theta| <= 1.5 / sigma of |E e^{i theta s} - exp(-sigma^2 theta^2 / 2)|,
    computed exactly (blur multiplies the base characteristic function by a Gaussian factor; the scale cancels)."""
    b = par["blur"]
    phi = _base_chf(par["kind"], np.sqrt(1 - b * b) * THETA, par) * np.exp(-b * b * THETA ** 2 / 2)
    return float(np.max(np.abs(phi - np.exp(-THETA ** 2 / 2))))


def cumulants34(par):
    """Exact standardized third and fourth cumulants (blur and scale included)."""
    kind, b = par["kind"], par["blur"]
    k3 = {"gamma": 2 / np.sqrt(par.get("k", 1.0)), "skew0": np.sqrt(2.0)}.get(kind, 0.0)
    if kind == "sparse":
        k4 = 3 / par["q"] - 3
    elif kind == "impulsive":
        k4 = 3 * (par["nu"] - 2) / (par["q"] * (par["nu"] - 4)) - 3
    elif kind == "gamma":
        k4 = 6 / par["k"]
    else:
        k4 = {"bpsk": -2.0, "pam4": -1.36, "uniform": -1.2, "arcsine": -1.5, "laplace": 3.0,
              "zkmix": 0.0, "skew0": 0.0}[kind]
    return (1 - b * b) ** 1.5 * k3, (1 - b * b) ** 2 * k4


def _source_facts(par):
    """(KS distance to the nearest Gaussian, characteristic-function deviation) of one source law."""
    return ks_to_gaussian(cdf(par)), chf_deviation(par)


def main():
    from concurrent.futures import ProcessPoolExecutor
    metas = {name: G.make(name)[2] for name in G.DATASETS}
    jobs = [(name, i, par) for name, meta in metas.items() for i, par in enumerate(meta["sources"])]
    with ProcessPoolExecutor(4) as ex:
        res = dict(zip([(n, i) for n, i, _ in jobs], ex.map(_source_facts, [p for _, _, p in jobs])))
    out = ["Facts of every generated dataset (tests/generate_data.py); stated restrictions in brackets.", ""]
    worst_ks, worst_chf, worst_ang, eig_lo, eig_hi, sd_lo, sd_hi = 1.0, 1.0, 180.0, 1e9, 0.0, 1e9, 0.0
    for name in G.DATASETS:
        meta = metas[name]
        ang = meta["min_line_angle_deg"]
        lam = meta["noise_eigenvalues"]
        worst_ang = min(worst_ang, ang)
        eig_lo, eig_hi = min(eig_lo, lam[0]), max(eig_hi, lam[-1])
        out.append(f"{name}: r = {meta['r']} [5 or 6]; smallest angle between column lines {ang:.2f} deg [>= 25]; "
                   f"noise eigenvalues {lam[0]:.4f} .. {lam[-1]:.4f} [0.03 .. 0.3]")
        for i, par in enumerate(meta["sources"]):
            ks, dev = res[(name, i)]
            worst_chf = min(worst_chf, dev)
            k3, k4 = cumulants34(par)
            worst_ks = min(worst_ks, ks)
            sd_lo, sd_hi = min(sd_lo, par["scale"]), max(sd_hi, par["scale"])
            extra = "".join(f" {k}={par[k]:.3f}" for k in ("q", "nu", "k", "w") if k in par)
            tail = {"impulsive": "; eighth moment infinite", "zkmix": "; sixth moment infinite"}.get(par["kind"], "")
            out.append(f"   source {i + 1}: {par['kind']:9s}{extra} blur={par['blur']:.3f} sd={par['scale']:.3f} "
                       f"[1.0 .. 1.25]  CHF deviation on |theta| <= 1.5/sd {dev:.4f} [>= 0.06]  KS to nearest Gaussian {ks:.4f}  "
                       f"kappa3 {k3:+.3f}  kappa4 {k4:+.3f}{tail}")
    out += ["", f"Over all datasets: smallest characteristic-function deviation {worst_chf:.4f} (stated floor 0.06); "
                f"smallest KS distance to a Gaussian {worst_ks:.4f} (not stated; for information); smallest angle "
                f"{worst_ang:.2f} deg (stated 25); noise eigenvalues {eig_lo:.4f} .. {eig_hi:.4f} (stated 0.02 .. 0.15); "
                f"source sd {sd_lo:.3f} .. {sd_hi:.3f} (stated 1.0 .. 1.25). Every source has mean 0 and a finite "
                "fourth moment (impulsive: Student t with nu >= 6; zkmix: nu >= 4.5)."]
    (HERE / "facts.txt").write_text("\n".join(out) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(out[-2:]))


if __name__ == "__main__":
    main()

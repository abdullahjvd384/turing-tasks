"""Measured facts behind every bound the instruction states (task 393534). Writes facts.txt.
Exact for the stated laws: Z range and stationary mean from the normalised levels, corr(Z(t), Z(t + 2 ms))
from the generator (Markov: matrix exponential; redraw: exp(-2 / dwell); semi-Markov with i.i.d. values at
renewals: probability of no renewal in 2 ms under the equilibrium residual law), dark-period mean of the law
truncated at 30 ms by numerical integration; counts from the shipped files."""
import sys
from pathlib import Path

import numpy as np
from scipy import integrate, stats
from scipy.linalg import expm

TASK = Path(__file__).resolve().parents[3] / "tasks" / "task-393534"
sys.path.insert(0, str(TASK / "tests"))
import generate_data as G  # noqa: E402


def zfacts(z):
    z = G.normalise_z(z)
    if z["kind"] == "markov":
        lv = np.asarray(z["levels"]); Gm = np.asarray(z["gen"]); pi = G._stationary(Gm)
        m = pi @ lv; v = pi @ lv ** 2 - m * m
        corr = ((pi * lv) @ (expm(Gm * 2.0) @ lv) - m * m) / v
        lo, hi = lv[pi > 1e-12].min(), lv[pi > 1e-12].max()
    elif z["kind"] == "redraw":
        a = np.asarray(z["atoms"]); m = a.mean(); corr = np.exp(-2.0 / z["dwell"]); lo, hi = a.min(), a.max()
    else:
        v = np.asarray(z["vals"]); m = np.asarray(z["probs"]) @ v
        k, D = z["shape"], z["dwell"]
        surv = lambda u: stats.gamma.sf(u, k, scale=D / k)
        corr = 1.0 - integrate.quad(surv, 0.0, 2.0)[0] / D
        lo, hi = v.min(), v.max()
    return float(m), float(lo), float(hi), float(corr)


def dark_mean(law, cap=G.DARK_MAX):
    k = law["kind"]
    if k == "exp":
        dist = [(1.0, stats.expon(scale=law["mean"]))]
    elif k == "mix":
        dist = [(w, stats.expon(scale=mu)) for w, mu in zip(law["w"], law["means"])]
    elif k == "lognorm":
        dist = [(1.0, stats.lognorm(s=law["sigma"], scale=law["median"]))]
    else:
        dist = [(1.0, stats.gamma(law["shape"], scale=law["mean"] / law["shape"]))]
    mass = sum(w * d.cdf(cap) for w, d in dist)
    num = sum(w * integrate.quad(lambda x: x * d.pdf(x), 0, cap, limit=200)[0] for w, d in dist)
    return num / mass


def main():
    lines = []
    big_dev = 0
    rows = []
    for name in G.SPECS:
        p = G.spec(name)
        m, lo, hi, corr = zfacts(p["z"])
        sub = "environment/data" if name.startswith("dataset") else "tests/data"
        pre = "" if name.startswith("dataset") else "hidden_"
        n_ph = sum(1 for _ in open(TASK / sub / name / f"{pre}photons.csv")) - 1
        n_mol = sum(1 for _ in open(TASK / sub / name / f"{pre}molecules.csv")) - 1
        if name.startswith("dataset"):
            big_dev = max(big_dev, n_ph)
        dm = dark_mean(p["dark"])
        rows.append((name, n_mol, n_ph))
        lines.append(f"{name}: k_HL {p['kHL']} k_LH {p['kLH']} /ms; Z form {p['z']['kind']}, stationary mean {m:.6f}, "
                     f"range {lo:.3f}..{hi:.3f}, corr(2 ms) {corr:.3f}; dark law {p['dark']['kind']}, mean {dm:.3f} ms "
                     f"(<= {G.DARK_MAX} ms); eps_H {p['epsH']} eps_L {p['epsL']} eps_D {p['epsD']} "
                     f"(eps_L - eps_D {p['epsL'] - p['epsD']:.2f}, eps_H - eps_L {p['epsH'] - p['epsL']:.2f}); "
                     f"bright mean {p['bright']} ms; {n_mol} molecules, {n_ph} photons")
    hid = [r for r in rows if r[0].startswith("hidden")]
    lines.append(f"hidden: {min(r[1] for r in hid)}-{max(r[1] for r in hid)} molecules, "
                 f"{min(r[2] for r in hid)}-{max(r[2] for r in hid)} photons; largest development dataset {big_dev} "
                 f"photons; ratio {max(r[2] for r in hid) / big_dev:.4f}")
    lines.append("stated: 0.2 <= Z <= 4, mean 1, corr(Z(t), Z(t + 2 ms)) >= 0.8; dark mean in [0.1, 3] ms, no dark "
                 "period > 30 ms; eps_D <= 0.1, eps_L - eps_D >= 0.15, eps_H - eps_L >= 0.3")
    text = "\n".join(lines) + "\n"
    (Path(__file__).parent / "facts.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

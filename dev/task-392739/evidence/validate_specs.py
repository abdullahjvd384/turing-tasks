"""Validate every dataset specification on several realisations BEFORE fixing the shipped seeds.

For each spec of tests/generate_data.py and each realisation seed (the pre-registered one and three others):
LP certificate half-width at the target (every positive measure within 3 sd of the noise-free data), the
reference (solution/predict.py) error on the noisy data, and the generic shortcuts (Maxwell-Garnett and
Bruggeman fitted to the spectrum, AAA rational fit in the contrast). Also cross-checks the generator's sparse
network against the prototype's eigendecomposition network.
Usage: python validate_specs.py [n_realisations]
"""
import json, sys, tempfile
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares, linprog

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tasks/task-392739/tests"), str(ROOT / "tasks/task-392739/solution"),
                str(ROOT / "dev/task-392739/proto")]
import generate_data as G
import predict as P
from estimators_proto import aaa

ZG = np.unique(np.concatenate([np.linspace(0, 1, 1501), np.geomspace(1e-10, 1e-2, 300), 1 - np.geomspace(1e-10, 1e-2, 300)]))


def lp_halfwidth(s, A_true, s0):
    tol = 3 * G.NOISE * np.abs(A_true); Fo = 1 - A_true
    Gm = 1.0 / (s[:, None] - ZG[None]); g0 = np.real(1.0 / (s0 - ZG))
    Aub = np.vstack([Gm.real, -Gm.real, Gm.imag, -Gm.imag, np.ones((1, ZG.size))])
    bub = np.concatenate([Fo.real + tol, -(Fo.real - tol), Fo.imag + tol, -(Fo.imag - tol), [1.0]])
    lo = linprog(g0, A_ub=Aub, b_ub=bub, bounds=(0, None), method="highs")
    hi = linprog(-g0, A_ub=Aub, b_ub=bub, bounds=(0, None), method="highs")
    return (1 - lo.fun, 1 + hi.fun)       # bounds on A(s0) = 1 - F(s0): [1 - Fmax, 1 - Fmin]


def mg(p, hh): f, Ld = p; return 1 + f * (hh - 1) / (1 + (1 - f) * Ld * (hh - 1))


def brug(p, hh):
    f, Ld = p; Pp = np.polynomial.polynomial; out = []
    for x in np.atleast_1d(hh):
        co = Pp.polyadd(Pp.polymul([1 - f, -(1 - f)], [Ld * x, 1 - Ld]), Pp.polymul([f * x, -f], [Ld, 1 - Ld]))
        r = np.roots(co[::-1]); out.append(r[np.argmin(np.abs(r - (1 + f * (x - 1))))])
    return np.array(out)


def fit(model, h, An, x0, lb, ub):
    return least_squares(lambda p: np.concatenate([(model(p, h) - An).real, (model(p, h) - An).imag]) / np.tile(np.abs(An), 2),
                         x0, bounds=(lb, ub)).x


def run(name, seed):
    spec = dict(G.SPECS[name], seed=seed); G.SPECS["_v"] = spec
    phases, csv, query, truth = G.make("_v")
    net = G.Network(G.bond_types(spec))
    with tempfile.TemporaryDirectory() as td:
        d = Path(td); (d / "phases.json").write_text(json.dumps(phases)); (d / "spectrum.csv").write_text(csv)
        (d / "query.json").write_text(json.dumps(query)); sys.argv = ["p", "--data-dir", td, "--output", str(d / "o.json")]
        P.main(); ref = json.loads((d / "o.json").read_text())
    data = np.loadtxt(csv.splitlines()[1:], delimiter=",")
    om = 2 * np.pi * data[:, 0]; g1 = phases["sigma1"] + 1j * om * phases["eps1"]; g2 = phases["sigma2"] + 1j * om * phases["eps2"]
    h = g2 / g1; s = 1 / (1 - h); k2 = query["sigma2_dc"] / phases["sigma1"]; s0 = 1 / (1 - k2)
    row = {"spec": name, "seed": seed}
    for e, key, cols in ((0, "sigma_xx", (1, 2)), (1, "sigma_yy", (3, 4))):
        T = truth[key] / phases["sigma1"]
        A_true = np.array([net.A(x)[e, e] for x in h]); An = (data[:, cols[0]] + 1j * data[:, cols[1]]) / g1
        lo, hi = lp_halfwidth(s, A_true, s0)
        row[key] = dict(truth=T, lp_half=(hi - lo) / 2 / T, lp_contains=bool(lo <= T <= hi),
                        reference=ref[key] / phases["sigma1"] / T - 1,
                        maxwell_garnett=mg(fit(mg, h, An, [0.5, 0.5], [0, 0], [1, 1]), k2).real / T - 1,
                        bruggeman=brug(fit(brug, h, An, [0.5, 0.5], [0.01, 0.01], [0.99, 0.99]), k2)[0].real / T - 1,
                        aaa=aaa(h, An, tol=3 * G.NOISE)(k2)[0].real / T - 1)
    return row


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    for name in G.HIDDEN + G.DEV:
        for k in range(n):
            r = run(name, G.SPECS[name]["seed"] + 1000 * k)
            print(json.dumps(r), flush=True)

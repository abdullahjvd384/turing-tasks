"""Class-edge stress datasets for informed-trade-reflexivity (identifiability attack at the edge of the stated class;
never shipped as graded data). Every bound of the instruction that a specification can touch is pushed to (or just
inside) its edge in at least one of them; the decision matrix is scaled so that the spectral radius of A_X is the
stated target.
edge_1: misreading at its upper bound (e = 0.15), damping at the upper bound (kappa 0.70) with rho(A_X) 0.82 (rho(A_N) 0.574: the longest evoked chains of
        the class); every kernel scale at the lower bound c = 2 s (most reaction mass inside the 2-s burst window),
        gamma at both bounds; leg count at the variance bound (geometric, mean 4.2, in 40 % of decisions: variance
        9.61); level at the stated spread bound (sd of L = 0.89 mean, log-sd 0.65 common / 0.405 instrument) with
        Markov-jump factors at the correlation bound (tau = 1200 s); daily amplitude 0.64 (hourly max / min 1.243).
edge_2: damping at the lower bound (kappa 0.10: almost no second-generation response, so kappa rests on few
        evoked parents) with rho(A_X) 0.82; slow kernels (c = 20 s, gamma 0.9 / 0.4 / 0.65); small bursts
        (1 + Poisson(0.3) legs in 25 % of decisions); no misreading (e = 0); log-OU factors at the correlation
        bound (tau = 1600 kappa(sd)) with the common factor at its smallest stated share (log-sd 0.545 common /
        0.54 instrument: sd of L = 0.89 mean); flat daily shape.
edge_3: misreading e = 0.15, damping at the upper bound (kappa 0.70) with a weak response (rho(A_X) 0.45) and strong cross-excitation;
        kernel scales at both bounds (2 / 20 / 2 s); leg delays piled at the end of the window (beta(4, 1)) with the
        legs mostly on other instruments; semi-Markov factors, tau 1200 s.
usage: python edge_specs.py <out_root>                     (generate edge_<e>_k<k>, two realisations each)
       python edge_specs.py --score <out_root> > edge_stress.txt   (score <out_root>/out/<method>_edge_<e>_k<k>.json,
                                                      runfit.py outputs, with the tolerances of tests/test_state.py)
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
import generate_data as G  # noqa: E402


def kappa_ou(sd):
    """tau multiplier so that a log-OU factor of log-sd sd meets corr >= 1 - u/1200 (as in the generator notes)."""
    return sd * sd * np.exp(sd * sd) / (np.exp(sd * sd) - 1)


def scaled(spec, rho):
    """Scale spec['BX'] so that the spectral radius of A_X = (I + M) BX equals rho."""
    cur = float(np.max(np.abs(np.linalg.eigvals(G.response_matrix(spec)))))
    spec["BX"] = (np.asarray(spec["BX"], float) * rho / cur).round(4).tolist()
    return spec


SD_TOT = 0.77
mixD = [[.70, .15, .15], [.15, .70, .15], [.15, .15, .70]]
G.SPECS["edge/edge_1"] = scaled(dict(
    seed=9391, err=.15, BX=[[.30, .06, .04], [.06, .26, .05], [.04, .08, .28]], kappa=.70,
    c=[2, 2, 2], g=[.4, .9, .4], m=[.00057, .00054, .00057], a=[.64, .64, .64], h=[15, 15, 15],
    C=dict(form="jump", sd=.65, tau=1200),
    Dq=dict(form="jump", sd=round(float(np.sqrt(SD_TOT ** 2 - .65 ** 2)), 3), tau=1200),
    burst=dict(p=.40, law="geom", nm=4.2, delay="unif", mix=mixD)), .82)
G.SPECS["edge/edge_2"] = scaled(dict(
    seed=9392, err=.0, BX=[[.30, .05, .00], [.05, .28, .05], [.00, .07, .30]], kappa=.10,
    c=[20, 20, 20], g=[.9, .4, .65], m=[.00160, .00160, .00160], a=[0., 0., 0.], h=[15, 15, 15],
    C=dict(form="logou", sd=.545, tau=float(np.ceil(1600 * kappa_ou(.545)))),
    Dq=dict(form="logou", sd=.54, tau=float(np.ceil(1600 * kappa_ou(.54)))),
    burst=dict(p=.25, law="poisson", nu=.3, delay="exp", scale=.3, mix=mixD)), .82)
G.SPECS["edge/edge_3"] = scaled(dict(
    seed=9393, err=.15, BX=[[.05, .30, .05], [.05, .05, .30], [.30, .05, .05]], kappa=.70,
    c=[2, 20, 2], g=[.65, .4, .9], m=[.00128, .00125, .00128], a=[.40, .20, .55], h=[13, 17, 15],
    C=dict(form="semimarkov", sd=.50, tau=1200), Dq=dict(form="semimarkov", sd=.45, tau=1200),
    burst=dict(p=.35, law="unif", nx=6, delay="beta", ba=4.0, bb=1.0,
               mix=[[.40, .30, .30], [.30, .40, .30], [.30, .30, .40]])), .45)



def score(root):
    import json
    import re
    src = (Path(__file__).resolve().parents[2] / "tests" / "test_state.py").read_text(encoding="utf-8")
    tol = {k: float(re.search(rf"^{k} = ([0-9.]+)", src, re.M).group(1)) for k in ("TOL_A", "TOL_K", "TOL_RHO", "TOL_F")}
    print(__doc__.split("usage")[0].strip())
    print()
    print(f"tolerances {tol}; worst = largest error / tolerance over the four checks")
    print(f"{'method':9s} {'set':10s} {'A max':>7s} {'kappa':>8s} {'rhoN':>8s} {'f max':>7s}  worst  seconds")
    for m in ("ref", "alt_ar", "alt_mmpp", "shared", "firstgen"):
        for e in (1, 2, 3):
            for k in (0, 1):
                p = root / "out" / f"{m}_edge_{e}_k{k}.json"
                if not p.exists():
                    continue
                r = json.loads(p.read_text()); t = json.loads((root / f"edge_{e}_k{k}" / "truth.json").read_text())
                A = np.asarray(r["response_matrix"], float); kap = float(r["damping"])
                eA = float(np.abs(A - np.asarray(t["response_matrix"])).max()); ek = kap - t["damping"]
                er = float(np.max(np.abs(np.linalg.eigvals(kap * A)))) - t["feedback_radius"]
                ef = float(np.abs(np.asarray(r["endogenous_fraction"]) - t["endogenous_fraction"]).max())
                q = {"A": eA / tol["TOL_A"], "K": abs(ek) / tol["TOL_K"], "R": abs(er) / tol["TOL_RHO"],
                     "f": ef / tol["TOL_F"]}
                w = max(q, key=q.get)
                print(f"{m:9s} edge_{e}_k{k}  {eA:7.4f} {ek:+8.4f} {er:+8.4f} {ef:7.4f}  {q[w]:5.2f}{w}  {r['seconds']:.0f}")


if __name__ == "__main__":
    if sys.argv[1] == "--score":
        score(Path(sys.argv[2]))
        sys.exit(0)
    root = Path(sys.argv[1])
    for name in ("edge/edge_1", "edge/edge_2", "edge/edge_3"):
        for k in (0, 1):
            rec = G.run_one(name, root / f"{name.split('/')[1]}_k{k}", k)
            print(name, k, rec["n_trades"], "rhoX", round(rec["response_radius"], 3), "rhoN",
                  round(rec["feedback_radius"], 3), "f", np.round(rec["endogenous_fraction"], 3),
                  "legs var", round(rec["legs_variance"], 2))

"""Which edge of the stated class breaks the identification of beta? (follow-up of edge_check.py: edge_1, at the
OLD bounds, gave beta 0.16 for a true 1.0).

Variants (urgency law {0, v1, r v1} with equal positive weights and mean 1; sd(ln nu | nu > 0) = ln(r) / 2):
  corner    the NEW stated class at once: Var 1.1, sdlog 0.5, c 18/15/18, gamma 0.75/1.45/1.0, column sums 0.38, beta 1
  c_mod     corner with c 8/6/8
  sd_wide   corner with sdlog 0.9
  more_rep  corner with column sums 0.50
  truth0    edge_1 data (offset 1), reference started at the true (c, gamma, beta): mixing failure or the data's answer?
usage: VAL_DATA=<dir> python edge_variants.py NAME [NAME ...]   -> appends to edge_results.jsonl
"""
import json
import math
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
HERE = Path(__file__).resolve().parent
sys.argv_saved = list(sys.argv)
import edge_check as EC  # noqa: E402  (registers edge/edge_1; imports generate_data as g and estimate as e)

g, e, np = EC.g, EC.e, EC.np


def law(var, sdlog):
    r = math.exp(2.0 * sdlog)
    # mean: w v1 (1 + r) = 1; second moment: w v1^2 (1 + r^2) = 1 + var
    v1 = (1.0 + var) * (1.0 + r) / (1.0 + r * r)
    w = 1.0 / (v1 * (1.0 + r))
    return dict(form="atoms", v=[0.0, v1, r * v1], w=[1.0 - 2.0 * w, w, w])


def A_with(colsum):
    base = np.array([[.20, .10, .05], [.10, .15, .10], [.05, .10, .20]])
    return (base * colsum / 0.35).tolist()


def spec(c=(18, 15, 18), sdlog=0.5, colsum=0.38, seed=44592):
    s = dict(g.SPECS["edge/edge_1"])
    s.update(seed=seed, A=A_with(colsum), c=list(c), gam=[0.75, 1.45, 1.0], beta=1.0, sal=law(1.1, sdlog))
    return s


VARIANTS = {"corner": spec(), "c_mod": spec(c=(8, 6, 8)), "sd_wide": spec(sdlog=0.9), "more_rep": spec(colsum=0.50),
            "sd_06": spec(sdlog=0.6), "sd_07": spec(sdlog=0.7)}


def fit(name, folder, tr, init=None):
    f = e.run(str(folder), init=init)
    A = np.asarray(f["A"]); At = np.asarray(tr["response_matrix"])
    rec = {"spec": name, "n_calls": tr["n_calls"], "seconds": round(f["seconds"], 1),
           "A_err": round(float(np.abs(A - At).max()), 4),
           "V_rel": round((f["V"] - tr["salience_variance"]) / tr["salience_variance"], 4),
           "beta": round(f["beta"], 4), "beta_true": tr["latency_exponent"],
           "c": [round(x, 2) for x in f["c"]], "gamma": [round(x, 3) for x in f["gamma"]],
           "law": {"var": round(tr["salience_variance"], 4), "sdlog": round(tr["sdlog_positive"], 4)}}
    with open(HERE / "edge_results.jsonl", "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


# round 2 (13:40): one factor of the corner at a time, toward the generated specifications
def spec2(**kw):
    s = spec()
    if "gam" in kw:
        s["gam"] = kw["gam"]
    if "burst" in kw:
        s["burst"] = kw["burst"]
    if "var" in kw:
        s["sal"] = law(kw["var"], 0.5)
    if "beta" in kw:
        s["beta"] = kw["beta"]
    return s


VARIANTS.update({
    "gam_mid": spec2(gam=[1.0, 1.1, 1.0]),
    "burst_lo": spec2(burst=dict(p=.04, count="poisson", lam=0.7, mix=g.mixing(.8), delay="exp", scale=.5)),
    "var_18": spec2(var=1.8),
    "beta_08": spec2(beta=0.8),
})


# round 3 (13:55): corner of the class with the upper-tail restriction E[nu 1{nu >= 3}] >= 0.2 (hardest law: Var 1.1,
# sdlog+ 0.5, the tail share exactly 0.2 from an atom at 3; least-squares solution of the four moment conditions)
R_LAW = dict(form="atoms", v=[0.0, 0.9239086481037435, 2.35127809702122, 3.0],
             w=[0.4176976602450914, 0.28892508434109554, 0.2267105887471464, 0.2 / 3])


def spec3(seed, beta=1.0):
    s = spec(seed=seed)
    s["sal"], s["beta"] = R_LAW, beta
    return s


VARIANTS.update({"r_corner": spec3(44593), "r_corner_b": spec3(44594), "r_mid": spec3(44595, beta=0.5)})


# round 4 (13:58): corner of a class tightened to just outside the generated values: Var 1.15, sdlog+ 0.6, tail share
# E[nu 1{nu >= 3}] 0.25, c 16/12/16, gamma 0.8/1.4/1.0, column sums 0.40, beta 0.95


def near_law():
    import numpy as _np
    from scipy.optimize import least_squares
    w3 = 0.25 / 3.0

    def res(x):
        a, b, wa, wb = x
        m = wa * a + wb * b + 3 * w3; m2 = wa * a * a + wb * b * b + 9 * w3
        p = _np.array([wa, wb, w3]); v = _np.log([a, b, 3.0]); p = p / p.sum(); mu = (p * v).sum()
        return [m - 1, m2 - 2.15, _np.sqrt((p * (v - mu) ** 2).sum()) - 0.6]
    a, b, wa, wb = least_squares(res, [0.5, 1.8, 0.3, 0.3], bounds=([0.05, 0.05, 0, 0], [2.9, 2.9, 1, 1])).x
    return dict(form="atoms", v=[0.0, float(a), float(b), 3.0], w=[float(1 - wa - wb - w3), float(wa), float(wb), w3])


def spec4(seed):
    s = spec(c=(16, 12, 16), colsum=0.40, seed=seed)
    s.update(gam=[0.8, 1.4, 1.0], beta=0.95, sal=near_law())
    return s


VARIANTS.update({"n_corner": spec4(44596), "n_corner_b": spec4(44597)})


# round 5 (14:08, author's decision: disclose the urgency-law families): the corner of each family (smallest variance
# allowed) with the harshest stated kernel / reply / burst settings of spec() and beta = 1


def spec5(sal, seed):
    s = spec(seed=seed)
    s["sal"] = sal
    return s


F_BETA = dict(form="beta", a=0.6)
F_LNORM = dict(form="lnorm", sig=1.25, b=8.5)
F_ATOMS = dict(form="atoms", v=[0.0, 0.9, 4.0], w=[1.0 - 0.1 - 0.6 / 0.9, 0.6 / 0.9, 0.1])
VARIANTS.update({"f_beta": spec5(F_BETA, 44601), "f_beta_b": spec5(F_BETA, 44602),
                 "f_lnorm": spec5(F_LNORM, 44603), "f_lnorm_b": spec5(F_LNORM, 44604),
                 "f_atoms": spec5(F_ATOMS, 44605), "f_atoms_b": spec5(F_ATOMS, 44606)})


# round 6 (14:15): family corners with the kernel restricted by its median: c_j (2^(1/gamma_j) - 1) <= 12 s (the median
# reply delay beyond 0.5 s for a call of urgency 1, untruncated); corner kernels at median 12 s with gamma 0.75 / 1.45 / 1.0


def spec6(sal, seed):
    s = spec5(sal, seed)
    gam = [0.75, 1.45, 1.0]
    s["gam"] = gam
    s["c"] = [min(18.0, 12.0 / (2 ** (1 / x) - 1)) for x in gam]
    return s


VARIANTS.update({"m_beta": spec6(F_BETA, 44611), "m_beta_b": spec6(F_BETA, 44612),
                 "m_lnorm": spec6(F_LNORM, 44613), "m_lnorm_b": spec6(F_LNORM, 44614),
                 "m_atoms": spec6(F_ATOMS, 44615), "m_atoms_b": spec6(F_ATOMS, 44616)})


# round 7 (16:45, final review): the true smallest-variance atoms member (variance bound 1.1 binds: {0, 0.8333, 4} with
# weights 0.18 / 0.72 / 0.10, sdlog+ 0.513) and the beta family at the widened bound a = 0.65 (Var 1.135)
F_ATOMS2 = dict(form="atoms", v=[0.0, 2.1 - 1.6 and (0.6 / 0.72), 4.0], w=[0.18, 0.72, 0.10])
F_BETA2 = dict(form="beta", a=0.65)
VARIANTS.update({"m2_atoms": spec6(F_ATOMS2, 44621), "m2_atoms_b": spec6(F_ATOMS2, 44622),
                 "m2_beta": spec6(F_BETA2, 44623), "m2_beta_b": spec6(F_BETA2, 44624)})


if __name__ == "__main__":
    data = Path(os.environ["VAL_DATA"])
    for name in sys.argv[1:]:
        if name == "truth0":
            folder = data / "edge_1_k1"
            tr = json.loads((folder / "truth.json").read_text(encoding="utf-8"))
            s = g.SPECS["edge/edge_1"]
            fit("edge_1_truth_start", folder, tr, init=(s["c"], s["gam"], s["beta"]))
            continue
        g.SPECS["edge/" + name] = VARIANTS[name]
        folder = data / f"edge_{name}"
        tr = g.one("edge/" + name, folder, 0)
        fit(name, folder, tr)

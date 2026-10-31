"""Prototype generator: #393534's model + per-call salience nu (mean 1, bounded by NU_MAX) multiplying the
number of responses a call evokes.  usage: python sim.py <name> <out_dir> [offset]"""
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "g34", str(Path(__file__).resolve().parents[2] / "../tasks/task-393534/tests/generate_data.py"))
g34 = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(g34)

D, T_END = 3, g34.T_END
NU_MAX = 8.0


def sal_moments(s):
    """Exact mean-1 variance of the salience law."""
    f = s["form"]
    if f == "two":            # 0 w.p. 1-p, 1/p w.p. p
        return 1.0 / s["p"] - 1.0
    if f == "beta":           # NU_MAX * Beta(a, (NU_MAX - 1) a)
        return (NU_MAX - 1.0) / (NU_MAX * s["a"] + 1.0)
    if f == "lnorm":          # lognormal(0, sig) truncated at b, rescaled to mean 1; b chosen so max <= NU_MAX
        sg = s["sig"]
        Phi = lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
        lb = math.log(s["b"])
        m1 = math.exp(sg * sg / 2) * Phi((lb - sg * sg) / sg) / Phi(lb / sg)
        m2 = math.exp(2 * sg * sg) * Phi((lb - 2 * sg * sg) / sg) / Phi(lb / sg)
        return m2 / m1 ** 2 - 1.0
    raise ValueError(f)


def sal_draw(rng, s, n):
    f = s["form"]
    if f == "two":
        return np.where(rng.uniform(size=n) < s["p"], 1.0 / s["p"], 0.0)
    if f == "beta":
        return NU_MAX * rng.beta(s["a"], (NU_MAX - 1.0) * s["a"], n)
    if f == "lnorm":
        sg, lb = s["sig"], math.log(s["b"])
        out = np.empty(0)
        while out.size < n:
            x = rng.normal(0.0, sg, 2 * n)
            out = np.r_[out, x[x <= lb]]
        x = np.exp(out[:n])
        Phi = lambda x: 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))
        m1 = math.exp(sg * sg / 2) * Phi((lb - sg * sg) / sg) / Phi(lb / sg)
        return x / m1
    raise ValueError(f)


def simulate(spec, rng):
    A = np.asarray(spec["A"], float)
    cm = spec["cm"]
    times, species, cause = [], [], []
    for i in range(D):
        ts, lv = g34.level_path(rng, spec["level"])
        lam_max = lv.max() * spec["m"][i] * (1.0 + spec["amp"][i]) * 1.0001
        n = rng.poisson(lam_max * T_END)
        x = np.sort(rng.uniform(0.0, T_END, n))
        reg = np.searchsorted(ts, x, side="right") - 1
        lam = lv[reg] * spec["m"][i] * g34.shape((x % g34.DAY) / 3600.0, spec["amp"][i], spec["peak"][i])
        keep = rng.uniform(0.0, 1.0, n) < lam / lam_max
        for t0 in x[keep]:
            times.append(t0); species.append(i); cause.append(0)
            if rng.uniform() < cm["p"]:
                nf = g34.cm_count(rng, cm)
                regs = rng.choice(D, nf, p=cm["mix"][i])
                for r, dl in zip(regs, g34.cm_delays(rng, cm, nf)):
                    if t0 + dl < T_END:
                        times.append(t0 + dl); species.append(int(r)); cause.append(1)
    nus = list(sal_draw(rng, spec["sal"], len(times)))
    parents = [-1] * len(times)
    frontier = list(range(len(times)))
    while frontier:
        nxt = []
        for k in frontier:
            j, tk, nu = species[k], times[k], nus[k]
            for i in range(D):
                nc = rng.poisson(A[i, j] * nu)
                if nc:
                    for dl in g34.lomax_delays(rng, spec["c"][j], spec["g"][j], nc):
                        if tk + dl < T_END:
                            times.append(tk + dl); species.append(i); cause.append(2); nxt.append(len(times) - 1)
                            parents.append(k)
                            nus.append(float(sal_draw(rng, spec["sal"], 1)[0]))
        frontier = nxt
    times = np.round(np.asarray(times), 3); species = np.asarray(species); cause = np.asarray(cause)
    nus = np.asarray(nus); parents = np.asarray(parents)
    order = np.lexsort((species, times))
    nch = np.bincount(parents[parents >= 0], minlength=len(times))
    A = np.asarray(spec["A"]); cb = T_END - times
    z = lambda cc, gg: 1.0 - (1.0 + 600.0 / cc) ** (-gg)
    G = np.array([1.0 if b >= 600 else (1 - (1 + b / spec["c"][j]) ** (-spec["g"][j])) / z(spec["c"][j], spec["g"][j]) for b, j in zip(cb, species)])
    m = A.sum(0)[species] * G
    global V_COMPLETE
    V_COMPLETE = float((nch * (nch - 1.0)).sum() / (m ** 2).sum() - 1.0)
    return times[order], species[order], cause[order], nus[order]


SPECS = {}
for nm, base, sal in [("p1", "hidden/dataset_1", dict(form="two", p=0.3)),
                      ("p2", "hidden/dataset_3", dict(form="beta", a=0.5)),
                      ("p3", "hidden/dataset_6", dict(form="lnorm", sig=1.0, b=6.0)),
                      ("p4", "hidden/dataset_4", dict(form="beta", a=2.0))]:
    s = dict(g34.SPECS[base]); s["sal"] = sal; s["seed"] = s["seed"] + 7
    SPECS[nm] = s

# round 2: lighter kernel tails (gamma 0.8-1.3), larger column sums, ~1.4x the calls
for nm, base, sal, g, Ascale, mscale in [
        ("q1", "hidden/dataset_1", dict(form="two", p=0.3), [1.0, 1.2, 0.9], 1.3, 1.4),
        ("q2", "hidden/dataset_3", dict(form="beta", a=0.5), [0.9, 1.1, 1.3], 1.2, 1.4),
        ("q3", "hidden/dataset_6", dict(form="lnorm", sig=1.0, b=6.0), [1.2, 0.85, 1.0], 1.2, 1.4),
        ("q4", "hidden/dataset_4", dict(form="beta", a=0.25), [1.0, 1.0, 1.1], 2.0, 1.2)]:
    s = dict(g34.SPECS[base]); s["sal"] = sal; s["seed"] = s["seed"] + 17
    s["g"] = g; s["A"] = (np.asarray(s["A"]) * Ascale).tolist(); s["m"] = [x * mscale for x in s["m"]]
    SPECS[nm] = s


if __name__ == "__main__":
    name, out = sys.argv[1], Path(sys.argv[2]); off = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    spec = SPECS[name]
    t, c, cause, nu = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * off))
    g34.write_dataset(out, t, c)
    rec = g34.truth_record(spec, t, c, cause)
    rec["salience"] = spec["sal"]; rec["salience_variance"] = sal_moments(spec["sal"])
    rec["nu_sample_var"] = float(nu.var()); rec["V_complete"] = V_COMPLETE; rec["nu_max"] = float(nu.max())
    (out / "truth.json").write_text(json.dumps(rec, indent=1))
    print(name, rec["n_calls"], "rho", round(rec["spectral_radius"], 3), "V", round(rec["salience_variance"], 3),
          "f", np.round(rec["response_fraction"], 3))

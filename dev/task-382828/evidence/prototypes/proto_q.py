"""Prototype: 10th/90th percentiles of the scatter eps = M - (a + b(eta - 2.5)) at eta0 in {2.3, 2.7}:
truth from the generator vs fitted variants."""
import sys, json, math, time
import numpy as np, pandas as pd
from scipy.special import ndtr
from scipy.optimize import brentq
sys.path.insert(0, "dev/task-382828/provenance"); sys.path.insert(0, "dev/task-382828/evidence")
import generate_data as GD, variants as V
E = V.E
ETAS = (2.3, 2.7); PS = (0.10, 0.90)


def mix_quantile(p, w, mu, sd):
    f = lambda x: sum(wi * ndtr((x - m) / s) for wi, m, s in zip(w, mu, sd)) - p
    return brentq(f, -10, 10, xtol=1e-9)


def truth_q(S):
    S = {**GD.COMMON, **S}
    out = []
    for e in ETAS:
        fe = float(GD.early_fraction(np.array([e]), S)[0]); sd = float(GD.scatter_sd(np.array([e]), S)[0])
        out.append([mix_quantile(p, [1 - fe, fe], [-fe * S["Delta"], (1 - fe) * S["Delta"]], [sd, sd]) for p in PS])
    return np.array(out)


def fit_q(gal, meta, name):
    spec = V.VARIANTS[name]
    a0, b0 = E.quick_start(gal, meta)
    one = V.Variant(gal, meta, **{**spec, "shape": "fixed"})
    r1 = one.fit(one.base_start(a0, b0)); model, x = one, r1.x
    if spec["shape"] != "fixed":
        v = V.Variant(gal, meta, **spec); best = None
        for p0 in E.mixture_starts(v, a0, b0, r1.x):
            r = v.fit(p0)
            if best is None or r.fun < best.fun:
                best = r
        model, x = v, best.x
    a, b, c, th, delta, phi, kappa = model.split(x)
    out = []
    for e in ETAS:
        sig = math.exp(np.interp(e, model.G, model.S @ c))
        if model.F is None:
            out.append([-1.2815516 * sig, 1.2815516 * sig])
        else:
            f = 1 / (1 + math.exp(-np.interp(e, model.G, model.F @ phi)))
            out.append([mix_quantile(p, [1 - f, f], [-f * delta, (1 - f) * delta], [sig, sig * math.exp(kappa)]) for p in PS])
    return a, b, np.array(out)


if __name__ == "__main__":
    src = sys.argv[1]; names = sys.argv[2].split(",")
    specs = sorted(GD.HIDDEN)
    for spec in specs:
        S = GD.HIDDEN[spec]; tq = truth_q(S)
        if src == "real":
            T = "tasks/task-382828/tests/data"
            gal = pd.read_csv(f"{T}/{spec}/hidden_galaxies.csv"); meta = json.load(open(f"{T}/{spec}/hidden_survey.json"))
        else:
            g = GD.simulate(S, seed=S["seed"] + 7919 * (int(src) + 1))
            gal = pd.DataFrame({k: g[k] for k in ("cz", "mag", "mag_err", "logw", "logw_err")}); meta = GD.survey_meta(S)
        for v in names:
            t = time.time(); a, b, q = fit_q(gal, meta, v)
            dq = q - tq
            print(json.dumps(dict(src=src, spec=spec, variant=v, err_zp=round(a - S["a"], 4), err_slope=round(b - S["b"], 3),
                                  truth_q=np.round(tq, 3).tolist(), err_q=np.round(dq, 3).tolist(), max_err_q=round(float(np.abs(dq).max()), 3),
                                  sec=round(time.time() - t))), flush=True)

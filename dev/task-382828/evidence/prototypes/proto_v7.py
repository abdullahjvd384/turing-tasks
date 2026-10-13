"""Prototype v7: catalogue incompleteness near the magnitude limit (v5b scatter structure unchanged).

The catalogue keeps a galaxy with measured mag <= mag_limit with probability C(mag), a
non-increasing completeness that is 1 well above the limit. Tested against the v5b careful
blind-trial program and the reference variants (which assume a sharp cut), on the same surveys.

usage: python proto_v7.py <shape> <rep> <spec,spec,...> <estimator,estimator,...>
  shape: a key of SHAPES; estimator: a variant name of variants.py or label=path/to/estimate.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "provenance")); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import generate_data as GD  # noqa: E402
import variants as V  # noqa: E402
from proto_v5 import run_program  # noqa: E402


def _logistic(d, m50, w):            # d = mag - mag_limit (<= 0)
    return 1.0 / (1.0 + np.exp((d - m50) / w))


SHAPES = {
    "sharp": lambda d: np.ones_like(d),
    # smooth sigmoid: 50% at 0.30 mag above the limit, about 5% at the limit
    "logi": lambda d: _logistic(d, -0.30, 0.10),
    # linear decline over the last magnitude, from 1 to 0.35 at the limit
    "ramp": lambda d: np.clip(1.0 - 0.65 * (d + 1.0), 0.35, 1.0),
    # two-step: 1, then 0.6 over the last 0.7 mag, then 0.25 over the last 0.25 mag
    "stair": lambda d: np.where(d < -0.7, 1.0, np.where(d < -0.25, 0.6, 0.25)),
}


def simulate(S, shape, seed):
    """GD.simulate with the completeness C(mag - mag_limit) applied on top of the sharp cut."""
    S = {**GD.COMMON, **S}
    rng = np.random.default_rng(seed)
    cmin, cmax, sv = S["cz_min"], S["cz_max"], S["sigma_v"]
    rlo, rhi = max(cmin - 6 * sv, 100.0), cmax + 6 * sv
    keep, got = [], 0
    while got < S["n"]:
        N = 200000
        r = (rlo ** 3 + rng.random(N) * (rhi ** 3 - rlo ** 3)) ** (1 / 3)
        cz = r + sv * rng.standard_normal(N)
        eta = GD.sample_eta(rng, N, S)
        M = S["a"] + S["b"] * (eta - 2.5) + GD.draw_eps(rng, eta, S)
        mu = 5 * np.log10(r) + 15
        cosi = rng.uniform(0.0, np.cos(np.radians(45.0)), N)
        tani = np.sqrt(1 - cosi ** 2) / np.maximum(cosi, 1e-12)
        sx = np.sqrt(S["sx0"] ** 2 + (S["sx_i"] / tani) ** 2)
        sm = rng.uniform(S["sm_lo"], S["sm_hi"], N)
        x = eta + sx * rng.standard_normal(N)
        m = M + mu + sm * rng.standard_normal(N)
        d = m - S["mag_limit"]
        sel = (d <= 0) & (cz >= cmin) & (cz <= cmax)
        sel &= rng.random(N) < SHAPES[shape](np.minimum(d, 0.0))
        keep.append(dict(cz=cz[sel], mag=m[sel], mag_err=sm[sel], logw=x[sel], logw_err=sx[sel]))
        got += int(sel.sum())
    return {k: np.concatenate([b[k] for b in keep])[:S["n"]] for k in keep[0]}


def main():
    shape, rep, specs, ests = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(","), sys.argv[4].split(",")
    for spec in specs:
        S = GD.HIDDEN[spec]
        tq = GD.scatter_quantiles(S)
        g = simulate(S, shape, S["seed"] + 7919 * (rep + 1))
        gal = pd.DataFrame({"cz": np.round(g["cz"], 1), "mag": np.round(g["mag"], 3), "mag_err": np.round(g["mag_err"], 3),
                            "logw": np.round(g["logw"], 4), "logw_err": np.round(g["logw_err"], 4)})
        meta = GD.survey_meta(S)
        print(json.dumps(dict(shape=shape, spec=spec, n=len(gal), truth_q=np.round(tq, 3).tolist())), flush=True)
        for e in ests:
            label = e.split("=", 1)[0]
            t = time.time()
            try:
                if "=" in e:
                    a, b, q = run_program(e.split("=", 1)[1], gal, meta)
                elif label in ("c_oracle", "c_free", "c_logistic"):       # reference with the completeness staircase
                    import compl
                    a, b, q, cc = compl.fit(gal, meta, label[2:], SHAPES[shape])
                    print(json.dumps(dict(est=label + "_C", C_at_delta=dict(zip([0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
                          np.round(cc[[0, 4, 8, 12, 16, 20]], 3).tolist())),
                          true=np.round(SHAPES[shape](-np.array([0.025, 0.225, 0.425, 0.625, 0.825, 1.025])), 3).tolist())), flush=True)
                else:
                    a, b, q, _, _ = V.fit_variant(gal, meta, label)
            except Exception as exc:
                print(json.dumps(dict(shape=shape, spec=spec, rep=rep, est=label, error=repr(exc)[:200], sec=round(time.time() - t))), flush=True)
                continue
            eq = np.array(q) - np.array(tq)
            print(json.dumps(dict(shape=shape, spec=spec, rep=rep, est=label, err_zp=round(a - S["a"], 4), err_slope=round(b - S["b"], 3),
                                  err_q=np.round(eq, 3).tolist(), max_err_q=round(float(np.abs(eq).max()), 3),
                                  sec=round(time.time() - t))), flush=True)


if __name__ == "__main__":
    main()

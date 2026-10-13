"""Prototype v5: candidate hidden structures beyond v4, tested against the blind-trial programs and
the reference variants on the same simulated surveys.

usage: python proto_v5.py <candidate> <rep> <spec,spec,...> <estimator,estimator,...>
  estimator: a variant name of variants.py, "mix3" (three populations), or
             label=path/to/estimate.py  (a trial program, run as the verifier runs it).
Candidates are extra keys merged into each hidden parameter set (generate_data.HIDDEN).
"""
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "provenance")); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
import generate_data as GD  # noqa: E402
import variants as V  # noqa: E402

TRIAL_PYTHON = "C:/Users/abdul/tf_trials/venv/Scripts/python.exe"
NONE = dict(fb_lo=0.0, fb_mid=2.25, fb_w=0.07, Delta_b=0.0)
CANDIDATES = {
    "v4": dict(NONE),
    # v4 at three times the sample size
    "v4_big": dict(NONE, n=36000),
    # a brighter minority among slow rotators (third population)
    "bright_low": dict(fb_lo=0.35, fb_mid=2.25, fb_w=0.07, Delta_b=0.9),
    # the fainter population is common at both ends and rare in between: its fraction falls from
    # fd to fe_lo near eta = fd_mid and rises to fe_hi near eta = fe_mid (non-monotonic shape)
    "vshape": dict(NONE, fe_lo=0.10, fe_hi=0.85, fe_mid=2.56, fe_w=0.03, fd=0.55, fd_mid=2.38, fd_w=0.03),
    "vshape_soft": dict(NONE, fe_lo=0.10, fe_hi=0.85, fe_mid=2.58, fe_w=0.05, fd=0.55, fd_mid=2.36, fd_w=0.05),
    # symmetric: the same high fraction at both ends, so the shape has no net trend with eta
    "vsym": dict(NONE, fe_lo=0.10, fe_hi=0.85, fe_mid=2.60, fe_w=0.035, fd=0.85, fd_mid=2.40, fd_w=0.035),
    "vsym_soft": dict(NONE, fe_lo=0.10, fe_hi=0.85, fe_mid=2.61, fe_w=0.05, fd=0.85, fd_mid=2.39, fd_w=0.05),
    "vsym_mid": dict(NONE, fe_lo=0.12, fe_hi=0.80, fe_mid=2.60, fe_w=0.04, fd=0.70, fd_mid=2.40, fd_w=0.04),
    # the dip moved to faster rotators, where the spread is small and both edges are well populated
    "vmid": dict(NONE, fe_lo=0.08, fe_hi=0.85, fe_mid=2.65, fe_w=0.035, fd=0.85, fd_mid=2.45, fd_w=0.035),
    "vmid_soft": dict(NONE, fe_lo=0.10, fe_hi=0.82, fe_mid=2.65, fe_w=0.045, fd=0.82, fd_mid=2.45, fd_w=0.045),
    # structure between the graded widths 2.35, 2.55, 2.75, which all sit on the high plateau
    "comb2": dict(NONE, fe_lo=0.08, fe_hi=0.85, dips=((2.40, 2.50), (2.60, 2.70)), dip_w=0.02),
    "comb2w": dict(NONE, fe_lo=0.08, fe_hi=0.85, dips=((2.39, 2.51), (2.59, 2.71)), dip_w=0.025),
    "dip1": dict(NONE, fe_lo=0.08, fe_hi=0.85, dips=((2.60, 2.70),), dip_w=0.02),
    # v6 candidates: bands about 0.055 dex wide with sharp edges, 0.035 dex from a graded width, so a
    # scatter model with ~0.07-dex resolution blurs band into plateau at the graded width
    "nar2": dict(NONE, fe_lo=0.08, fe_hi=0.85, dips=((2.385, 2.44), (2.585, 2.64)), dip_w=0.008),
    "nar3": dict(NONE, fe_lo=0.08, fe_hi=0.85, dips=((2.385, 2.44), (2.46, 2.515), (2.585, 2.64)), dip_w=0.008),
    # islands: each graded width sits on a narrow plateau (0.07 dex) between bands with sharp edges,
    # plateau fraction 0.70 so the 10th percentile lies inside the bright population, not in the gap
    "isl": dict(NONE, fe_lo=0.08, fe_hi=0.70, dips=((2.385, 2.515), (2.585, 2.715)), dip_w=0.010),
    "isl_soft": dict(NONE, fe_lo=0.08, fe_hi=0.70, dips=((2.385, 2.515), (2.585, 2.715)), dip_w=0.015),
    "isl_s20": dict(NONE, fe_lo=0.08, fe_hi=0.70, dips=((2.385, 2.515), (2.585, 2.715)), dip_w=0.020),
    "isl_s25": dict(NONE, fe_lo=0.08, fe_hi=0.70, dips=((2.38, 2.52), (2.58, 2.72)), dip_w=0.025),
    "isl_s20_48k": dict(NONE, fe_lo=0.08, fe_hi=0.70, dips=((2.385, 2.515), (2.585, 2.715)), dip_w=0.020, n=48000),
    # islands plus large peculiar velocities and a low velocity cut (many nearby, distance-uncertain galaxies)
    "isl_sv350": dict(NONE, fe_lo=0.08, fe_hi=0.70, dips=((2.385, 2.515), (2.585, 2.715)), dip_w=0.020,
                      sigma_v=350.0, cz_min=600.0),
    "isl_sv500": dict(NONE, fe_lo=0.08, fe_hi=0.70, dips=((2.385, 2.515), (2.585, 2.715)), dip_w=0.020,
                      sigma_v=500.0, cz_min=500.0),
    # islands in a local-volume survey: every galaxy has sigma_v / cz >= 0.056
    "isl_local": dict(NONE, fe_lo=0.08, fe_hi=0.70, dips=((2.385, 2.515), (2.585, 2.715)), dip_w=0.020,
                      sigma_v=450.0, cz_min=500.0, cz_max=8000.0),
    "isl85": dict(NONE, fe_lo=0.08, fe_hi=0.85, dips=((2.385, 2.515), (2.585, 2.715)), dip_w=0.010),
    # the shipped v5b structure at other sample sizes
    "v5b": dict(NONE),
    "v5b_48k": dict(NONE, n=48000),
    "vshape_big": dict(NONE, fe_lo=0.10, fe_hi=0.85, fe_mid=2.56, fe_w=0.03, fd=0.55, fd_mid=2.38, fd_w=0.03, n=30000),
}
EXTRA_ETAS = (2.2, 2.45)            # also reported, not graded


def fractions(eta, S):
    if "dips" in S:                     # high plateau with one or more dips [lo, hi] of edge width dip_w
        L = lambda x: 1.0 / (1.0 + np.exp(-x))
        fe = np.full(np.shape(eta), S["fe_hi"], float)
        for lo, hi in S["dips"]:
            fe = fe - (S["fe_hi"] - S["fe_lo"]) * (L((eta - lo) / S["dip_w"]) - L((eta - hi) / S["dip_w"]))
    else:
        fe = GD.early_fraction(eta, S)  # since v5 the generator itself has the low-width term (fd)
    fb = S["fb_lo"] / (1.0 + np.exp((eta - S["fb_mid"]) / S["fb_w"]))
    return fe, fb


def draw_eps(rng, eta, S):
    fe, fb = fractions(eta, S)
    u = rng.random(len(eta))
    off = np.where(u < fe, S["Delta"], np.where(u > 1.0 - fb, -S["Delta_b"], 0.0))
    return off - (fe * S["Delta"] - fb * S["Delta_b"]) + GD.scatter_sd(eta, S) * rng.standard_normal(len(eta))


def truth_q(S, etas=GD.QUANTILE_ETAS):
    S = {**GD.COMMON, **S}
    out = []
    for e in etas:
        fe, fb = (float(v[0]) for v in fractions(np.array([e]), S))
        sd = float(GD.scatter_sd(np.array([e]), S)[0])
        m = fe * S["Delta"] - fb * S["Delta_b"]
        ws, mus = (1 - fe - fb, fe, fb), (-m, S["Delta"] - m, -S["Delta_b"] - m)
        row = []
        for p in GD.QUANTILE_PROBS:
            lo, hi = -20.0, 20.0
            for _ in range(200):
                mid = 0.5 * (lo + hi)
                c = sum(w * 0.5 * math.erfc(-(mid - mu) / (sd * math.sqrt(2.0))) for w, mu in zip(ws, mus))
                lo, hi = (mid, hi) if c < p else (lo, mid)
            row.append(0.5 * (lo + hi))
        out.append(row)
    return out


def run_program(path, gal, meta):
    work = Path(tempfile.mkdtemp(prefix="tfp_")); d = work / "data"; d.mkdir()
    df = gal.copy(); df.insert(0, "galaxy", np.arange(1, len(df) + 1))
    lines = ["galaxy,cz,mag,mag_err,logw,logw_err"] + [
        f"{int(r.galaxy)},{r.cz:.1f},{r.mag:.3f},{r.mag_err:.3f},{r.logw:.4f},{r.logw_err:.4f}" for r in df.itertuples()]
    (d / "galaxies.csv").write_bytes(("\n".join(lines) + "\n").encode())
    (d / "survey.json").write_text(json.dumps(meta))
    try:
        subprocess.run([TRIAL_PYTHON, path, "--data-dir", str(d), "--output", str(work / "o.json")], cwd=work,
                       capture_output=True, text=True, timeout=1800)
        o = json.loads((work / "o.json").read_text())
        return o["zero_point"], o["slope"], o["scatter_quantiles"]
    finally:
        shutil.rmtree(work, ignore_errors=True)


def main():
    cand, rep, specs, ests = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(","), sys.argv[4].split(",")
    GD.draw_eps = draw_eps
    for spec in specs:
        S = {**GD.HIDDEN[spec], **CANDIDATES[cand]}
        tq = truth_q(S)
        g = GD.simulate(S, seed=S["seed"] + 15485863 * (rep + 1))
        # the files hold rounded values: fit what a program would read
        gal = pd.DataFrame({"cz": np.round(g["cz"], 1), "mag": np.round(g["mag"], 3), "mag_err": np.round(g["mag_err"], 3),
                            "logw": np.round(g["logw"], 4), "logw_err": np.round(g["logw_err"], 4)})
        meta = GD.survey_meta(S)
        print(json.dumps(dict(spec=spec, n=len(gal), truth_q=np.round(tq, 3).tolist(),
                              truth_q_extra=np.round(truth_q(S, EXTRA_ETAS), 3).tolist())), flush=True)
        for e in ests:
            label = e.split("=", 1)[0]
            t = time.time()
            try:
                if "=" in e:
                    a, b, q = run_program(e.split("=", 1)[1], gal, meta)
                elif label == "mix3":       # staged 1/2/3-population fit
                    import mix3
                    r = mix3.fit3(gal, meta)
                    a, b, q = r["three"]
                else:
                    a, b, q, _, _ = V.fit_variant(gal, meta, label)
            except Exception as exc:            # a trial program that crashed or timed out
                print(json.dumps(dict(cand=cand, spec=spec, rep=rep, est=label, error=repr(exc)[:200], sec=round(time.time() - t))), flush=True)
                continue
            eq = np.array(q) - np.array(tq)
            print(json.dumps(dict(cand=cand, spec=spec, rep=rep, est=label, err_zp=round(a - S["a"], 4), err_slope=round(b - S["b"], 3),
                                  err_q=np.round(eq, 3).tolist(), max_err_q=round(float(np.abs(eq).max()), 3),
                                  sec=round(time.time() - t))), flush=True)


if __name__ == "__main__":
    main()

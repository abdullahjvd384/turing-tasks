"""Lag covariances of the window used in data_plots.txt (bars 180-209): data, reference fit, and the model at the TRUE
parameters (profile by the reference's NNLS given the true kernel and level). Tells whether a gap between data and fit in
this window is shared by the truth (sampling variability of this realisation) or is a misfit of the reference.
usage: python window_truth_check.py <task_dir> <oracle_parts_dir> 6,5,1 > window_truth_check.txt"""
import json, os, sys
import numpy as np
TASK = sys.argv[1]; PARTS = sys.argv[2]
sys.path.insert(0, os.path.join(TASK, "solution"))
import estimate as R  # noqa: E402

G = json.load(open(os.path.join(TASK, "tests", "data", "ground_truth.json")))
for k in map(int, sys.argv[3].split(",")):
    ds = f"hidden_{k}"; g = G[ds]
    counts, mask = R.read_bars(os.path.join(TASK, "tests", "data", ds, "hidden_bars.csv"))
    P = R.Problem(counts, mask)
    def win(x):
        md = P.model(x); Kc, Ko, _ = P.level_terms(x[15:])
        return R.Cov(md["W"], md["Wbar"], md["B"], md["mean"], Kc, Ko).block(180).reshape(R.BLK, R.D, R.BLK, R.D)
    A = np.asarray(g["branching_matrix"], float)
    v = lambda sd: np.exp(sd ** 2) - 1.0  # noqa: E731
    xl = [np.log(v(g["day_sd"])), np.log(v(g["traffic_sd"])), np.log(g["traffic_mean_dwell_s"] - R.TAU_MIN),
          np.log(v(g["level_sd"])), np.log(g["level_mean_dwell_s"] - R.TAU_MIN)]
    xtrue = np.concatenate([A.ravel(), g["kernel"]["gamma"], np.log(g["kernel"]["c"]), xl])
    xfit = np.asarray(json.load(open(os.path.join(PARTS, f"oracle__{ds}.json")))["diag"]["x"])
    Cf, Ct = win(xfit), win(xtrue)
    y = counts.astype(float); full = mask[:, 180:180 + R.BLK].all(1); yb = y[full, 180:180 + R.BLK, :]
    r = yb - yb.mean(0); Ce = np.einsum("sbi,scj->bicj", r, r) / (full.sum() - 1)
    print(f"{ds} window bars 180-209: var(N0) and cov(N1(t),N0(t+lag)) data / fit / truth")
    for lag in (0, 1, 2, 5, 15):
        bb = np.arange(0, R.BLK - lag)
        m = lambda C: np.mean([C[b, :, b + lag, :] for b in bb], 0)  # noqa: E731
        e_, f_, t_ = m(Ce), m(Cf), m(Ct)
        print(f"  lag {lag:2d}: var(N0) {e_[0,0]:5.2f} / {f_[0,0]:5.2f} / {t_[0,0]:5.2f}   var(N1) {e_[1,1]:5.2f} / {f_[1,1]:5.2f} / {t_[1,1]:5.2f}"
              f"   cov {e_[1,0]:5.2f} / {f_[1,0]:5.2f} / {t_[1,0]:5.2f}")

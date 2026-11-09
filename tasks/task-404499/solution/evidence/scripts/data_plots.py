"""Text plots of the synthetic data and comparison with the reference (README, "Synthetic data and comparison with the
reference"; the upload holds no images).

usage: python data_plots.py <task_dir> <oracle_parts_dir> > data_plots.txt
For each hidden file: (1) mean errors per minute by half-hour, data vs the reference's fitted mean (its fitted
profile propagated through its fitted resolvent), service 0; (2) lag covariances of the bar counts in the middle of
the session (bars 180-209), data (across sessions) vs the reference's fitted model, for the diagonal and for the
pairs (1, 0) and (0, 1) at lags 0, 1, 2, 5 and 15, with the session-bootstrap standard error of the data values: the asymmetry of the cross-covariance at lags >= 1 is the
directional information that bar data still carry.
"""
import json
import os
import sys

import numpy as np

TASK, PARTS = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(TASK, "solution"))
import estimate as R  # noqa: E402


def bar(v, vmax, width=40):
    n = int(round(width * v / vmax)) if vmax > 0 else 0
    return "#" * n


def main():
    for k in range(1, 7):
        ds = f"hidden_{k}"
        counts, mask = R.read_bars(os.path.join(TASK, "tests", "data", ds, "hidden_bars.csv"))
        rec = json.load(open(os.path.join(PARTS, f"oracle__{ds}.json")))
        x = np.asarray(rec["diag"]["x"])
        P = R.Problem(counts, mask)
        md = P.model(x)
        Kc, Ko, _ = P.level_terms(x[15:])
        cb = R.Cov(md["W"], md["Wbar"], md["B"], md["mean"], Kc, Ko)
        y = counts.astype(float)
        print(f"\n=== {ds}: mean errors per minute of service 0 by half-hour (data '#', reference fit 'o' column)")
        m = mask[:, :, None]
        dat = (y * m).sum(0) / np.maximum(m.sum(0), 1)
        vmax = max(dat[:, 0].reshape(13, 30).mean(1).max(), md["mean"][:, 0].reshape(13, 30).mean(1).max())
        for h in range(13):
            dv = dat[h * 30:(h + 1) * 30, 0].mean(); mv = md["mean"][h * 30:(h + 1) * 30, 0].mean()
            t = 9 * 60 + 30 + 30 * h
            print(f"  {t // 60:02d}:{t % 60:02d}  data {dv:6.2f}  fit {mv:6.2f}  {bar(dv, vmax)}")
        b0 = 180
        C = cb.block(b0).reshape(R.BLK, R.D, R.BLK, R.D)
        full = mask[:, b0:b0 + R.BLK].all(1)
        yb = y[full, b0:b0 + R.BLK, :]
        r = yb - yb.mean(0)
        Ce = np.einsum("sbi,scj->bicj", r, r) / (full.sum() - 1)
        print(f"  lag covariances, bars {b0}-{b0 + R.BLK - 1} ({full.sum()} complete sessions): data / reference fit")
        rng = np.random.default_rng(1)
        boot = []
        for _ in range(400):                      # session bootstrap of the empirical lag covariances
            idx = rng.integers(0, yb.shape[0], yb.shape[0])
            rb = yb[idx] - yb[idx].mean(0)
            boot.append(np.einsum("sbi,scj->bicj", rb, rb) / (len(idx) - 1))
        for lag in (0, 1, 2, 5, 15):
            bb = np.arange(0, R.BLK - lag)
            m_ = np.mean([C[b, :, b + lag, :] for b in bb], 0); e_ = np.mean([Ce[b, :, b + lag, :] for b in bb], 0)
            se = np.std([np.mean([Cb[b, :, b + lag, :] for b in bb], 0) for Cb in boot], 0)
            diag = " ".join(f"{e_[i, i]:5.2f}/{m_[i, i]:5.2f}" for i in range(3))
            print(f"    lag {lag:2d}: diag {diag}   cov(N1(t), N0(t+lag)) {e_[1, 0]:5.2f}/{m_[1, 0]:5.2f}"
                  f"   cov(N0(t), N1(t+lag)) {e_[0, 1]:5.2f}/{m_[0, 1]:5.2f}   bootstrap s.e. of the data: "
                  f"var(N0) {se[0, 0]:.2f}, cov {se[1, 0]:.2f}")


if __name__ == "__main__":
    main()

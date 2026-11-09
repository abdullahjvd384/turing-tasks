"""Figures of the README's physical-premise table, computed from the generator's specs and the shipped files.

usage: python premise_facts.py <task_dir> > premise_facts.txt
Kernel figures are exact for the stated truncated Lomax (numerical integration); data figures come from the shipped
bars.csv / hidden_bars.csv; the true endogenous fractions and counts from tests/data/ground_truth.json and the
generator (dev truth recomputed by simulation with the shipped seeds).
"""
import json
import os
import sys

import numpy as np

TASK = sys.argv[1]
sys.path.insert(0, os.path.join(TASK, "tests"))
import generate_data as gd  # noqa: E402

D, NBAR = 3, 390


def kernel_stats(c, g):
    s = np.linspace(0.0, 600.0, 1200001)
    w = (1.0 + s / c) ** (-(1.0 + g)); w /= w.sum()
    cdf = np.cumsum(w)
    q = lambda p: float(s[np.searchsorted(cdf, p)])  # noqa: E731
    same = float((w * np.clip(1.0 - s / 60.0, 0.0, None)).sum())
    return dict(median=q(0.5), p90=q(0.9), beyond60=float(w[s > 60].sum()), beyond120=float(w[s > 120].sum()),
                within1=float(w[s <= 1].sum()), same_minute=same)


def read(path):
    raw = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    S = raw[:, 0].max() + 1
    counts = np.zeros((S, NBAR, D)); mask = np.zeros((S, NBAR), bool)
    counts[raw[:, 0], raw[:, 1]] = raw[:, 2:5]; mask[raw[:, 0], raw[:, 1]] = True
    return counts, mask


def outages(mask):
    n, lens = 0, []
    for row in mask:
        b = 0
        while b < NBAR:
            if row[b]:
                b += 1; continue
            e = b
            while e < NBAR and not row[e]:
                e += 1
            n += 1; lens.append(e - b); b = e
    return n, lens


def main():
    truth = json.load(open(os.path.join(TASK, "tests", "data", "ground_truth.json")))
    print("# premise facts for binned-error-cascades (computed by solution/evidence/scripts/premise_facts.py)")
    for name, spec in gd.SPECS.items():
        kind, ds = name.split("/")
        if kind == "dev":
            path = os.path.join(TASK, "environment", "data", ds, "bars.csv"); key = ds
        else:
            key = ds.replace("dataset_", "hidden_"); path = os.path.join(TASK, "tests", "data", key, "hidden_bars.csv")
        counts, mask = read(path)
        rec = mask[:, :, None]
        per_min = (counts * rec).sum((0, 1)) / mask.sum()
        daily = np.array([(counts[s] * rec[s]).sum() / mask[s].sum() for s in range(counts.shape[0])])
        prof = (counts * rec).sum((0, 2)) / np.maximum(mask.sum(0), 1)
        open30, mid = prof[:30].mean(), prof[150:240].mean()
        n_out, lens = outages(mask)
        ks = [kernel_stats(c, g) for c, g in zip(spec["c"], spec["g"])]
        A = np.array(spec["A"])
        f = truth[key]["endogenous_fraction"] if key in truth else None
        print(f"\n{name} ({key})")
        print(f"  errors per minute per service: {np.round(per_min, 2).tolist()}; per session (all services) "
              f"{(counts * rec).sum() / counts.shape[0]:.0f}")
        print(f"  day-to-day variation of the per-minute rate (CV over sessions): {daily.std() / daily.mean():.3f}")
        print(f"  first 30 min / 10:00-14:00 window error rate: {open30 / mid:.2f}")
        print(f"  outages: {n_out}, {sum(lens)} minutes ({sum(lens) / mask.size:.2%}), length {min(lens)}-{max(lens)}")
        print(f"  kernel median {[round(k['median'], 1) for k in ks]} s, p90 {[round(k['p90'], 1) for k in ks]} s, "
              f"beyond 60 s {[round(k['beyond60'], 3) for k in ks]}, beyond 120 s {[round(k['beyond120'], 3) for k in ks]}, "
              f"within 1 s {[round(k['within1'], 3) for k in ks]}, same minute {[round(k['same_minute'], 3) for k in ks]}")
        print(f"  A diag {np.diag(A).tolist()} max off-diag {A[~np.eye(3, dtype=bool)].max():.2f}; spectral radius "
              f"{np.max(np.abs(np.linalg.eigvals(A))):.3f}" + (f"; endogenous fractions {np.round(f, 3).tolist()}" if f else ""))
        print(f"  level: day log-sd {spec['day_sd']}, traffic log-sd {spec['traffic_sd']} dwell "
              f"{spec['traffic_dwell'] / 60:.0f} min, health log-sd {spec['lev_sd']} dwell {spec['dwell'] / 60:.1f} min")
        print(f"  P(>= 2 children | parent) of the largest column sum {A.sum(0).max():.2f}: "
              f"{1 - np.exp(-A.sum(0).max()) * (1 + A.sum(0).max()):.3f}")


if __name__ == "__main__":
    main()

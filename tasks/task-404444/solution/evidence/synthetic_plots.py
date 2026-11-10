"""Text plots of the synthetic data (the upload holds code and data files only, no images) and the comparison of the
reference's estimates with the generator's values.

usage:
  python synthetic_plots.py dev <dataset_dir> <window start s> <bin s> <number of bins> <truth.json> <key> <estimate.json>
      plots 1-3 from the data files alone (no fitting), then plot 4: the reference's estimate of that dataset (#)
      against the generator's value (|) for every scored quantity. <truth.json> holds generate_data.py's truth records
      (dev/task-404444/dev_truth.json), <key> the dataset's key in it, <estimate.json> the reference's deliverable.
  python synthetic_plots.py hidden <tests/data> <diagnostics.json> <replay_answers.json>
      plot 5: for each hidden file, the diagonal of the response matrix (where the level crux acts): the generator's
      value, the reference's live output (diagnostics.json of a verifier run) and #393534's reference (level on the
      exogenous calls only; replay_answers.json, keyed by SHA-256 of calls.csv).
"""
import csv
import hashlib
import json
import sys

import numpy as np


def bar(e, v, top, width=50):
    pe = int(round(width * e / top)); pv = int(round(width * v / top))
    b = ["#" if c < pe else " " for c in range(width + 1)]
    b[min(max(pv, 0), width)] = "|"
    return "".join(b)


def dev(d, t0, width, nb, truth_path, key, est_path):
    rows = list(csv.DictReader(open(f"{d}/calls.csv")))
    t = np.array([float(r["time"]) for r in rows])
    k = np.array([int(r["species"]) for r in rows])
    edges = t0 + width * np.arange(nb + 1)
    H = np.array([np.histogram(t[k == j], edges)[0] for j in range(3)])
    print("PLOT 1. Recorded calls per bin, one column per species (0, 1, 2), then all three as a bar (one # per call).")
    for b in range(nb):
        print(f"{(edges[b] - t0) / 3600:5.2f} h |{H[0, b]:3d} {H[1, b]:3d} {H[2, b]:3d} | " + "#" * int(H[:, b].sum()))
    day = ((t % 86400.0) / 3600.0).astype(int)
    cnt = np.bincount(day, minlength=24)
    print("PLOT 2. Recorded calls per clock hour, all days and species (bar: share of the busiest hour).")
    for h in range(24):
        print(f"{h:02d}:00 {cnt[h]:6d} |" + "#" * int(round(50 * cnt[h] / cnt.max())))
    print("PLOT 3. Share of calls followed by a call of the same / another species within the lag, against independent")
    print("        Poisson processes with each species' mean rate during the busiest 16 hours of the day.")
    busy = np.argsort(cnt)[-16:]
    inb = np.isin(day, busy)
    rate = np.bincount(k[inb], minlength=3) / (16 * 3600.0 * (t.max() - t.min()) / 86400.0)
    nxt_same = np.full(len(t), np.inf); nxt_other = np.full(len(t), np.inf)
    for j in range(3):
        tj = t[k == j]
        pos = np.searchsorted(tj, t, side="right")
        gap = np.where(pos < len(tj), tj[np.minimum(pos, len(tj) - 1)] - t, np.inf)
        nxt_same = np.where(k == j, gap, nxt_same)
        nxt_other = np.where(k != j, np.minimum(nxt_other, gap), nxt_other)
    for lag in (2, 10, 60):
        os_, oo = float((nxt_same[inb] <= lag).mean()), float((nxt_other[inb] <= lag).mean())
        ps = float(np.mean([1.0 - np.exp(-rate[j] * lag) for j in k[inb]]))
        po = float(np.mean([1.0 - np.exp(-(rate.sum() - rate[j]) * lag) for j in k[inb]]))
        print(f"{lag:3d} s  same species  observed {os_:5.3f} |{'#' * int(round(os_ * 50)):<50}|")
        print(f"       same species  Poisson  {ps:5.3f} |{'.' * int(round(ps * 50)):<50}|")
        print(f"       other species observed {oo:5.3f} |{'#' * int(round(oo * 50)):<50}|")
        print(f"       other species Poisson  {po:5.3f} |{'.' * int(round(po * 50)):<50}|")
    tr = json.load(open(truth_path))[key]; est = json.load(open(est_path))
    print(f"PLOT 4. Reference estimate (#) against the generator's value (|), {key}.")
    A, At = np.asarray(est["response_matrix"]), np.asarray(tr["response_matrix"])
    items = [(f"A[{i}][{j}]", A[i, j], At[i, j], 0.5) for i in range(3) for j in range(3)]
    items += [("spectral radius", float(max(abs(np.linalg.eigvals(A)))), tr["spectral_radius"], 0.5)]
    items += [(f"fraction {i}", est["response_fraction"][i], tr["response_fraction"][i], 0.6) for i in range(3)]
    for name, e, v, top in items:
        print(f"{name:16s} est {e:6.3f} true {v:6.3f} err {e - v:+.3f} |{bar(e, v, top)}| scale 0..{top}")


def hidden(data, diag_path, replay_path):
    truth = json.load(open(f"{data}/ground_truth.json"))
    diag = json.load(open(diag_path))
    v393534 = json.load(open(replay_path))["v393534"]
    print("PLOT 5. Diagonal of the response matrix on every hidden file: the generator's value (|), the reference's live")
    print("        output (R, #) and #393534's reference, which lets the level drive the spontaneous calls only (V, #).")
    print("        Scale 0 to 0.5. err = estimate - truth; tolerance 0.035.")
    for ds in sorted(truth):
        sha = hashlib.sha256(open(f"{data}/{ds}/hidden_calls.csv", "rb").read()).hexdigest()
        At = np.asarray(truth[ds]["response_matrix"])
        R = np.asarray([[float(x) for x in row] for row in diag[ds]["output"]["response_matrix"]])
        V = np.asarray(v393534[sha]["response_matrix"])
        for i in range(3):
            print(f"{ds} A[{i}][{i}] R {R[i, i]:5.3f} ({R[i, i] - At[i, i]:+.3f}) |{bar(R[i, i], At[i, i], 0.5)}|")
            print(f"{'':16s} V {V[i, i]:5.3f} ({V[i, i] - At[i, i]:+.3f}) |{bar(V[i, i], At[i, i], 0.5)}|")


if __name__ == "__main__":
    if sys.argv[1] == "dev":
        a = sys.argv[2:]
        dev(a[0], float(a[1]), float(a[2]), int(a[3]), a[4], a[5], a[6])
    else:
        hidden(*sys.argv[2:5])

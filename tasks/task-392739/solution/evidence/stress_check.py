"""Identifiability floor of the stated class (investigation justified by weak identifiability seen during design:
a zero-kurtosis source at sd 0.8 next to three BPSK sources was invisible to both correct methods; the class was
narrowed to sd >= 1.0, noise eigenvalues <= 0.15, blur <= 0.15, and the light-tailed ternary zero-kurtosis law was
replaced by `zkmix`). Generates extra datasets at the EDGE of the stated
class (r = 6 or 5; zero-kurtosis sources at the smallest stated sd 1.0 and the largest blur; BPSK sources, whose
characteristic function has zeros; the largest noise), runs the reference and the comparator on each, and records
the count, the largest matched angle and the reference's rank-test ratios.

usage: python stress_check.py <config index>      (appends one line per method to stress_check.jsonl)"""
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tests"))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import generate_data as G  # noqa: E402
import estimate  # noqa: E402
import comparator  # noqa: E402
from grade_fits import worst_angle  # noqa: E402

# (seed, families); every zero-kurtosis source gets sd 1.0 and blur 0.15, every noise eigenvalue 0.15 x U(0.6, 1)
CONFIGS = [
    (7701, ("zkmix", "zkmix", "bpsk", "bpsk", "bpsk", "uniform")),
    (7702, ("zkmix", "skew0", "bpsk", "bpsk", "impulsive", "impulsive")),
    (7703, ("zkmix", "zkmix", "impulsive", "impulsive", "sparse", "arcsine")),
    (7704, ("zkmix", "zkmix", "zkmix", "bpsk", "laplace", "uniform")),
    (7705, ("zkmix", "skew0", "skew0", "bpsk", "bpsk", "laplace")),
    (7706, ("zkmix", "zkmix", "bpsk", "pam4", "pam4", "impulsive")),
    (7707, ("zkmix", "bpsk", "bpsk", "bpsk", "bpsk", "uniform")),
    (7708, ("zkmix", "zkmix", "skew0", "laplace", "laplace", "gamma")),
    (7709, ("zkmix", "zkmix", "bpsk", "laplace", "uniform")),
    (7710, ("zkmix", "zkmix", "zkmix", "bpsk", "pam4")),
]


def make(seed, kinds):
    g = np.random.default_rng(seed)
    r = len(kinds)
    A = G.mixing(r, g, False)
    pars = []
    for k in kinds:
        p = G.draw_params(k, g)
        if k in ("zkmix", "skew0"):
            p["scale"], p["blur"] = 1.0, G.BLUR_MAX
        pars.append(p)
    S = np.stack([G.source(G.N_SNAPSHOTS, g, p) for p in pars])
    Q, _ = np.linalg.qr(g.standard_normal((G.D, G.D)))
    lam = G.NOISE_EIG[1] * g.uniform(0.6, 1.0, G.D)
    N = (Q * np.sqrt(lam)) @ g.standard_normal((G.D, G.N_SNAPSHOTS))
    return (A @ S + N).T.astype(np.float32), A


def main():
    seed, kinds = CONFIGS[int(sys.argv[1])]
    X, A = make(seed, kinds)
    for name, fn in (("reference", lambda: estimate.identify(X, info=info)), ("comparator", lambda: comparator.identify(X))):
        info = {}
        t0 = time.time()
        Ah = fn()
        rec = {"config": int(sys.argv[1]), "seed": seed, "families": kinds, "method": name, "r_true": len(kinds),
               "r_out": int(Ah.shape[1]), "seconds": round(time.time() - t0, 1),
               "worst_angle": round(float(worst_angle(Ah, A)), 3) if Ah.shape[1] == len(kinds) else None,
               "rank_ratios": info.get("ratios2")}
        with open(HERE / "stress_check.jsonl", "a", newline="\n") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()

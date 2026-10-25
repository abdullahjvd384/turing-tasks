"""Score every stored run (fits_*.jsonl) against the generating mixing matrices, with the verifier's own rule
(tests/test_state.py: exact count, then a one-to-one matching with every line angle <= TOL_ANGLE_DEG).
Development truth comes from the generator (tests/generate_data.py), hidden truth from tests/data/ground_truth.json.

usage: python grade_fits.py [tol]      prints one row per method and dataset and writes calibration_table.txt"""
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
sys.path.insert(0, str(TASK / "tests"))
import generate_data as G  # noqa: E402

TOL = float(sys.argv[1]) if len(sys.argv) > 1 else None
if TOL is None:
    TOL = float(re.search(r"^TOL_ANGLE_DEG = (\d+\.\d+)$", (TASK / "tests" / "test_state.py").read_text(encoding="utf-8"),
                          re.M).group(1))


def truth():
    t = {k: np.array(v["mixing_columns"]).T for k, v in
         json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text()).items()}
    for name in G.DATASETS:
        if name.startswith("dataset_"):
            t[name] = G.make(name)[1]
    return t


def worst_angle(A_out, A_true):
    """Smallest possible largest matched line angle (degrees) over one-to-one matchings."""
    A_out = A_out / np.linalg.norm(A_out, axis=0)
    ang = np.degrees(np.arccos(np.clip(np.abs(A_out.T @ A_true), 0, 1)))
    n = ang.shape[0]
    return min(max(ang[i, p[i]] for i in range(n)) for p in itertools.permutations(range(n)))


def main():
    T = truth()
    rows = {}
    for f in sorted(HERE.glob("fits_*.jsonl")):
        for line in f.read_text().splitlines():
            r = json.loads(line)
            rows[(r["method"], r["dataset"])] = r          # the last record of a (method, dataset) pair counts
    order = sorted(T, key=lambda n: (not n.startswith("hidden"), n))
    out = [f"tolerance {TOL} degrees; cell = returned r / true r, largest matched angle (deg), runtime (s); "
           "* = fails the verifier's rule", ""]
    methods = sorted({m for m, _ in rows}, key=lambda m: (m not in ("reference", "comparator"), m))
    out.append(f"{'method':16s} " + " ".join(f"{n:>20s}" for n in order) + "   pass hidden")
    for m in methods:
        cells, npass = [], 0
        for n in order:
            r = rows.get((m, n))
            if r is None:
                cells.append(f"{'-':>20s}")
                continue
            a = r["answer"]
            A = np.array(a["mixing_columns"], dtype=float).T
            rt = T[n].shape[1]
            if a["num_sources"] != rt or A.shape[1] != rt:
                cells.append(f"{a['num_sources']}/{rt} {'count':>7s} {r['seconds']:5.0f}s*")
                continue
            w = worst_angle(A, T[n])
            ok = w <= TOL
            npass += ok and n.startswith("hidden")
            cells.append(f"{rt}/{rt} {w:7.2f} {r['seconds']:5.0f}s{' ' if ok else '*'}")
        out.append(f"{m:16s} " + " ".join(cells) + f"   {npass}/6")
    text = "\n".join(out) + "\n"
    print(text)
    (HERE / "calibration_table.txt").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()

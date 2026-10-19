"""hidden_6 calibration replicates with +0.3 errors: is the reference stuck in a local optimum? Fits the full
structure from the shipped start (warm start from the fit without factors) and from alternative starts
(latency location shifted, profile initialised elsewhere) and prints the unpenalised fit (BIC) and errors.
usage: python h6_multistart.py <rep> [<rep> ...]"""
import importlib.util, sys, tempfile
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "provenance"))
import generate_data as GD  # noqa: E402
spec = importlib.util.spec_from_file_location("ref", HERE.parents[2] / "tasks/task-382828/solution/estimate.py")
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
name = "hidden_6"
S = GD.SPECS[name]; t = GD.truth(S)
for rep in map(int, sys.argv[1:]):
    seed = 3_828_000 + 1000 * list(GD.SPECS).index(name) + rep
    with tempfile.TemporaryDirectory() as td:
        GD.write_dataset(Path(td), S, seed)
        raw = np.loadtxt(Path(td) / "reports.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
        cell = R.irrigation_cell(Path(td))
    d = R.make_reports(raw, S["S"], S["T"], cell)
    rows = tuple(range(2 * R.SPAN))
    r0 = R.fit_structure(d, S["TB"], ())
    res = [("shipped", R.fit_structure(d, S["TB"], rows, init=r0[3]))]
    for lab, th in (("profile_peak1", {0: np.log(3.0), 1: np.log(4.5), 2: np.log(3.0), 3: np.log(2.0), 4: np.log(1.4)}),
                    ("profile_flat_hi", {k: np.log(2.0) for k in range(R.SPAN)}),
                    ("dispatch_side", {R.SPAN + k: np.log(2.0) for k in range(3)})):
        init = dict(r0[3]); init["theta"] = th
        res.append((lab, R.fit_structure(d, S["TB"], rows, init=init)))
    for lab, r in res:
        print(f"rep {rep} {lab:16s} BIC {r[0]:.2f}  median {r[1] - t['median']:+.3f}  q95 {r[2] - t['q95']:+.3f}", flush=True)

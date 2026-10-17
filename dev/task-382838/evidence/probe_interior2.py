"""Candidate interior structures for hidden_3 on its real seed: auto-selected reference and a forced
travel-day-only (k=1) fit. usage: python probe_interior2.py <A|B|C>"""
import copy, importlib.util, sys, tempfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "dev/task-382838/provenance"))
import generate_data as G
spec = importlib.util.spec_from_file_location("ref", ROOT / "tasks/task-382838/solution/estimate.py")
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
CAND = {"A": dict(intake=[1.0, 1.0, 6.0], dispatch=[4.0]), "B": dict(intake=[1.0, 1.0, 4.0, 4.0], dispatch=[4.0]),
        "C": dict(intake=[1.0, 1.0, 5.0])}
c = sys.argv[1]; s = copy.deepcopy(G.SPECS["hidden_3"]); s["exposure"] = CAND[c]; t = G.truth(s)
ALL = R.CANDIDATES
with tempfile.TemporaryDirectory() as td:
    G.write_dataset(Path(td), s, s["seed"])
    raw = np.loadtxt(Path(td) / "reports.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    for label, cands in (("auto", ALL), ("forced k=1", (ALL[1],))):
        R.CANDIDATES = cands
        d = R.ReportList(raw[:, 1], raw[:, 2], raw[:, 3], s["T"])
        med, q = R.fit(d, s["TB"])
        print(f"{c} {CAND[c]} {label}: median {med - t['median']:+.3f} q95 {q - t['q95']:+.3f} selected {R.selected}", flush=True)

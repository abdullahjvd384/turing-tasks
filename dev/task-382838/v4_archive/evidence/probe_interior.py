"""Can an interior-position bump (x3 on the 3rd day after intake) be estimated at hidden sample sizes?
Compares the current reference (first/last two days) with a SPAN=3 version that adds a first-three /
last-three candidate. usage: python probe_interior.py <seed>"""
import copy, sys, tempfile, types
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "dev/task-382838/provenance"))
import generate_data as G
src = (ROOT / "tasks/task-382838/solution/estimate.py").read_text(encoding="utf-8")
def module(span, cands):
    s = src.replace("SPAN = 2 ", f"SPAN = {span} ").replace("CANDIDATES = ((), (0, 2), (0, 1, 2, 3))", f"CANDIDATES = {cands}")
    m = types.ModuleType(f"ref{span}"); exec(compile(s, f"ref{span}", "exec"), m.__dict__); return m
R2 = module(2, "((), (0, 2), (0, 1, 2, 3))")
R3 = module(3, "((), (0, 3), (0, 1, 3, 4), (0, 1, 2, 3, 4, 5))")
spec = copy.deepcopy(G.SPECS["hidden_3"]); spec["exposure"] = dict(intake=[1.0, 1.0, 3.0], dispatch=[4.0]); spec["n"] = 12000
t = G.truth(spec); seed = int(sys.argv[1])
with tempfile.TemporaryDirectory() as td:
    G.write_dataset(Path(td), spec, seed)
    raw = np.loadtxt(Path(td) / "reports.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    for name, R in (("ref_span2", R2), ("ref_span3", R3)):
        d = R.ReportList(raw[:, 1], raw[:, 2], raw[:, 3], spec["T"])
        med, q = R.fit(d, spec["TB"])
        print(f"seed {seed} {name}: median {med - t['median']:+.3f} q95 {q - t['q95']:+.3f} selected {R.selected}", flush=True)

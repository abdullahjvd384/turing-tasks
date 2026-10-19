"""Precision probe: errors and run times of the reference and of hist_density on one hidden spec at a larger n.
usage: python probe_bign.py <spec> <n> <seed> [overrides.json]"""
import copy, importlib.util, json, sys, tempfile, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "dev/task-382838/provenance"))
sys.path.insert(0, str(HERE))
import generate_data as G
import controls

name, n, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
s = copy.deepcopy(G.SPECS[name]); s["n"] = n
if len(sys.argv) > 4:
    s.update(json.loads(Path(sys.argv[4]).read_text()).get(name, {}))
t = G.truth(s)
spec = importlib.util.spec_from_file_location("ref", ROOT / "tasks/task-382838/solution/estimate.py")
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
with tempfile.TemporaryDirectory() as td:
    G.write_dataset(Path(td), s, seed)
    raw = np.loadtxt(Path(td) / "reports.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    t0 = time.time()
    med, q = R.fit(R.ReportList(raw[:, 1], raw[:, 2], raw[:, 3], s["T"]), s["TB"])
    t1 = time.time()
    print(f"{name} n={n} seed {seed} reference     median {med - t['median']:+.3f} q95 {q - t['q95']:+.3f}  {t1 - t0:.0f} s", flush=True)
    for m in sys.argv[5:] if len(sys.argv) > 5 else ["hist_density"]:
        t0 = time.time()
        med, q = controls.METHODS[m](td)
        print(f"{name} n={n} seed {seed} {m:13s} median {med - t['median']:+.3f} q95 {q - t['q95']:+.3f}  {time.time() - t0:.0f} s", flush=True)

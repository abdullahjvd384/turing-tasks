"""Candidate hidden specs vs the reference and two control methods (right_only, smooth_profile) from controls.py.
usage: python probe_design2.py <candidates.json> <seeds>"""
import copy, importlib.util, json, sys, tempfile
from multiprocessing import Pool
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "dev/task-392871/provenance"))
sys.path.insert(0, str(HERE))
import generate_data as G
CANDS = json.loads(Path(sys.argv[1]).read_text())


def one(job):
    label, seed, method = job
    import controls
    c = CANDS[label]
    s = copy.deepcopy(G.SPECS[c["base"]]); s.update(c["set"])
    t = G.truth(s)
    with tempfile.TemporaryDirectory() as td:
        G.write_dataset(Path(td), s, 7000 + seed)
        if method == "oracle":
            spec = importlib.util.spec_from_file_location("ref", ROOT / "tasks/task-392871/solution/estimate.py")
            R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
            raw = np.loadtxt(Path(td) / "claims.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
            med, q = R.fit(R.ClaimList(raw[:, 1], raw[:, 2], raw[:, 3], s["T"], R.delay_pmf(raw[:, 3], raw[:, 4], s["S"], s["T"]), s["S"]), s["TB"])
        else:
            med, q = controls.METHODS[method](td)
    return f"{label:10s} seed {seed} {method:15s} median {med - t['median']:+.3f}  q95 {q - t['q95']:+.3f}"


if __name__ == "__main__":
    jobs = [(l, s, m) for s in range(int(sys.argv[2])) for l in CANDS for m in ("oracle", "smooth_profile", "right_only")]
    with Pool(3) as pool:
        for line in pool.imap_unordered(one, jobs):
            print(line, flush=True)

"""Bias of the right-side-only rule (surveillance start ignored) vs the reference on candidate hidden specs.
usage: python probe_design.py <candidates.json> <seeds>   (candidates: {label: {"base": name, "set": {...}}})"""
import copy, importlib.util, json, sys, tempfile
from multiprocessing import Pool
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "dev/task-382828/provenance"))
import generate_data as G
spec = importlib.util.spec_from_file_location("ref", ROOT / "tasks/task-382828/solution/estimate.py")
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
CANDS = json.loads(Path(sys.argv[1]).read_text())


def one(job):
    label, seed = job
    c = CANDS[label]
    s = copy.deepcopy(G.SPECS[c["base"]]); s.update(c["set"])
    t = G.truth(s); S, T, TB = s["S"], s["T"], s["TB"]
    with tempfile.TemporaryDirectory() as td:
        G.write_dataset(Path(td), s, seed)
        raw = np.loadtxt(Path(td) / "reports.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    res = []
    for rule, p, s0 in (("right", R.delay_pmf(raw[:, 3], raw[:, 4], -10 ** 6, T), 0),
                        ("window", R.delay_pmf(raw[:, 3], raw[:, 4], S, T), S)):
        med, q = R.fit(R.ReportList(raw[:, 1], raw[:, 2], raw[:, 3], T, p, s0), TB)
        res.append(f"{rule} {med - t['median']:+.3f}/{q - t['q95']:+.3f}")
    return f"{label:12s} seed {seed}: " + "   ".join(res) + f"   (early dispatch<S share {np.mean(raw[:, 2] < S):.2f})"


if __name__ == "__main__":
    jobs = [(l, s) for s in range(int(sys.argv[2])) for l in CANDS]
    with Pool(3) as pool:
        for line in pool.imap_unordered(one, jobs):
            print(line, flush=True)

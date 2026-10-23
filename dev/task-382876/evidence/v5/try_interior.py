"""Prototype: does the old reference (unit risk on interior days) fail interior-effect sets, and
does the extended reference (smooth position profiles) pass them?  usage: python try_interior.py"""
import copy, importlib.util, json, multiprocessing as mp, sys, tempfile, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gen5 as G

def load(name):
    spec = importlib.util.spec_from_file_location(name, HERE / f"{name}.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m

def variants():
    v = {}
    b5, b3, b1 = G.SPECS["hidden_5"], G.SPECS["hidden_3"], G.SPECS["hidden_1"]
    def mk(base, ex, **kw):
        s = copy.deepcopy(base); s["exposure"] = ex; s.update(kw); return s
    v["I1_rampup"] = mk(b5, dict(since=[(0, 1.0), (7, 3.0)]))
    v["I2_decline"] = mk(b5, dict(since=[(0, 1.0), (10, 0.3)]))
    v["I3_midpeak"] = mk(b3, dict(since=[(0, 1.0), (4, 2.5)], until=[(0, 1.0), (4, 2.5)]))
    v["I4_dep_plus_ramp"] = mk(b1, dict(departure=[4.0], since=[(0, 1.0), (6, 2.5)]))
    return v

def job(a):
    name, rep = a
    spec = variants()[name]
    tr = G.truth(spec)
    out = dict(spec=name, rep=rep, truth=tr)
    with tempfile.TemporaryDirectory() as td:
        G.write_dataset(Path(td), spec, 7_700_000 + 100 * list(variants()).index(name) + rep)
        raw = np.loadtxt(Path(td) / "cases.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
        for est in ("est_old", "est5"):
            m = load(est); t0 = time.time()
            d = m.LineList(raw[:, 1], raw[:, 2], raw[:, 3], spec["T"])
            med, q = m.fit(d, spec["TB"])
            out[est] = [round(med - tr["median"], 3), round(q - tr["q95"], 3), str(m.selected), round(time.time() - t0)]
    return out

if __name__ == "__main__":
    names = sys.argv[1:] or list(variants())
    reps = 2
    with mp.Pool(4) as pool:
        for r in pool.imap_unordered(job, [(n, k) for k in range(reps) for n in names]):
            print(json.dumps(r), flush=True)

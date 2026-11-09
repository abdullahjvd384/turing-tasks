"""Size of the reference's truncations at its fitted parameters on hidden_2 (README, Reference solution):
martingale sources 40 -> 60 bars back, mean / level propagation 90 -> 150 bars, resolvent horizon 8192 -> 16384 s."""
import json, os, sys
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.join(HERE, "..", "..", "..", "tasks", "task-404499")
sys.path.insert(0, os.path.join(TASK, "solution"))
import estimate as E
counts, mask = E.read_bars(os.path.join(TASK, "tests", "data", "hidden_2", "hidden_bars.csv"))
x = np.array(json.load(open(os.path.join(HERE, "..", "evidence", "science_parts", "oracle__hidden_2.json")))["diag"]["x"])
def moments():
    P = E.Problem(counts, mask); md = P.model(x); Kc, Ko, _ = P.level_terms(x[15:])
    cb = E.Cov(md["W"], md["Wbar"], md["B"], md["mean"], Kc, Ko)
    return md["mean"], [cb.block(b0) for b0 in (0, 90, 180, 345)], P.nll_grad(x)[0]
m0, C0, f0 = moments()
for label, setter in (("KC 40 -> 60", lambda: setattr(E, "KC", 60)), ("KM 90 -> 150", lambda: setattr(E, "KM", 150)),
                      ("H 8192 -> 16384, NFFT 16384 -> 32768", lambda: (setattr(E, "H", 16384), setattr(E, "NFFT", 32768)))):
    saved = (E.KC, E.KM, E.H, E.NFFT); setter()
    E.KQ = E.KC + E.BLK; E.NS = E.KM + E.BLK; E.LAG = np.abs(np.arange(E.NS)[:, None] - np.arange(E.NS)[None, :])
    m1, C1, f1 = moments()
    print(f"{label}: max rel. change of the mean {np.max(np.abs(m1 - m0) / m0):.2e}, of block covariances "
          f"{max(np.max(np.abs(a - b)) / np.max(np.abs(b)) for a, b in zip(C1, C0)):.2e}, objective change {f1 - f0:+.3f}")
    E.KC, E.KM, E.H, E.NFFT = saved
    E.KQ = E.KC + E.BLK; E.NS = E.KM + E.BLK; E.LAG = np.abs(np.arange(E.NS)[:, None] - np.arange(E.NS)[None, :])

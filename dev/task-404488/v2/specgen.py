"""Build literal v2 SHIP specs: scale B to the target rho, generate once, rescale m to the target trade count."""
import sys, os, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "proto"))
import numpy as np
import gen as G
from concurrent.futures import ProcessPoolExecutor
M3, R = G.M3, G.R
txt = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "proto", "ship_v2.txt")).read()
txt = txt[:txt.index("for _k, _v")]
ns = dict(M3=M3, R=R, np=np); exec(txt, ns); SHIP = ns["SHIP"]
TARGET = {"dev/dataset_1": 50000, "dev/dataset_2": 54000, "dev/dataset_3": 52000, "hidden/dataset_1": 47000,
          "hidden/dataset_2": 56000, "hidden/dataset_3": 50000, "hidden/dataset_4": 58000, "hidden/dataset_5": 45000,
          "hidden/dataset_6": 53000}
for k, v in SHIP.items():
    r = v.pop("rho")
    v["B"] = (np.asarray(v["B"]) * r / max(abs(np.linalg.eigvals(G.trade_matrix(v))))).round(4).tolist()
def count(item):
    k, v = item
    sim = G.simulate(v, np.random.default_rng(v["seed"]))
    return k, sim["t"].size
if __name__ == "__main__":
    for it in range(2):
        with ProcessPoolExecutor(9) as ex:
            res = dict(ex.map(count, SHIP.items()))
        for k, n in res.items():
            print(it, k, n, flush=True)
            SHIP[k]["m"] = [round(x * TARGET[k] / n, 5) for x in SHIP[k]["m"]]
    json.dump(SHIP, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ship_v2.json"), "w"), indent=1)

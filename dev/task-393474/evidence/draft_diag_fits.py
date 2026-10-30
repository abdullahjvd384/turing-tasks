"""Localise the reference's miss on the draft hidden_5 record (dev/task-393474/evidence/draft_h5_data): variants of the
reference run in parallel. usage (repo root): python draft_diag_fits.py <out.jsonl>"""
import json, sys, time
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, "tasks/task-393474/solution")
import estimate as E
DATA = "dev/task-393474/evidence/draft_h5_data"
truth = json.load(open(DATA + "/truth.json"))
A = np.asarray(truth["branching_matrix"]); rho = truth["spectral_radius"]; f = np.asarray(truth["endogenous_fraction"])
VARIANTS = {"seed1": dict(seed=1), "long_chain": dict(burn=120, avg=80), "lost_ignore": dict(lost="ignore"),
            "lost_uniform_global": dict(lost="uniform_global")}
def one(name):
    t0 = time.time(); r = E.estimate(DATA, **VARIANTS[name]); Ah = np.asarray(r["branching_matrix"])
    return dict(variant=name, maxA=float(np.abs(Ah - A).max()), rho=float(np.max(np.abs(np.linalg.eigvals(Ah))) - rho),
                maxf=float(np.abs(np.asarray(r["endogenous_fraction"]) - f).max()), diag=np.round(np.diag(Ah), 3).tolist(),
                A_hat=np.round(Ah, 3).tolist(), sec=round(time.time() - t0))
if __name__ == "__main__":
    with Pool(4) as p, open(sys.argv[1], "a") as fh:
        for row in p.imap_unordered(one, list(VARIANTS)):
            fh.write(json.dumps(row) + "\n"); fh.flush()
            print(f"{row['variant']:20s} maxA {row['maxA']:.3f} rho {row['rho']:+.3f} maxf {row['maxf']:.3f} diag {row['diag']} {row['sec']}s", flush=True)

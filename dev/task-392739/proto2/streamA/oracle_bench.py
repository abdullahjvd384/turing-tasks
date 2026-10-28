"""Oracle bound per benchmark dataset: the same infections with EVERY infection detected (sim.simulate draws the
same random numbers whatever pi0, so pi0 = 1 reproduces the identical outbreak), fitted by ref_sem with the
flexible level. Separates the realisation's own sampling error from the cost of partial detection."""
import sys, json, time, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sim import simulate
import ref_sem as R
truth = json.loads((Path(__file__).resolve().parents[1] / "bench/truth.json").read_text())
for name in sys.argv[1:]:
    tr = truth[name]; seed = int(name[1:])
    td, cd, n = simulate(seed, np.array(tr["A"]), np.array(tr["mu"]), 1.0, tr["pi1"], tr["T"], 3.0, 6.0, tr["form"])
    assert n == tr["n_infections"], (n, tr["n_infections"])
    t0 = time.time()
    Ah, rho, _ = R.run(td.astype(float), cd.astype(np.int64), tr["T"], 1.0, 0.0, iters=120, avg=60)
    print(json.dumps(dict(name=name, rho_true=tr["rho"], rho_oracle=float(rho), err=float(rho - tr["rho"]),
                          seconds=round(time.time() - t0))), flush=True)

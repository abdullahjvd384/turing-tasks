import os; os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import numpy as np, json, sys
from family import G_of, D_of, mfpt, simulate_trace, check_bounds, KT

SPECS = {
 "E": dict(wells=[(2.0,3.0,0.0),(6.0,2.0,1.2),(10.0,2.0,0.0)], fc=2.0, obs=[-0.6,0,0.6], qry=[-2.5,2.5], qs=2.0, qe=10.0,
           D=dict(D0=np.sqrt(0.4*2.4), a1=np.log(6)/2, c1=6.0, w1=0.8), s=0.4, ntr=4, nfr=15000, seed=500),
"E2": dict(wells=[(2.0,3.0,0.0),(6.0,2.0,1.2),(10.0,2.0,0.0)], fc=2.0, obs=[-0.6,0,0.6], qry=[-2.5,2.5], qs=2.0, qe=10.0,
           D=dict(D0=float(np.sqrt(0.6*3.0)), a1=float(np.log(5)/2), c1=6.0, w1=0.8), s=0.35, ntr=4, nfr=15000, seed=600),
}

def make(name, spec):
    G, D = G_of(spec), D_of(spec)
    Fc = spec["fc"] * KT
    forces = [Fc + o for o in spec["obs"]]
    out = f"data_{name}"; os.makedirs(out, exist_ok=True)
    for i, F in enumerate(forces):
        y = np.array([simulate_trace(G, D, F, spec["nfr"], spec["s"], spec["seed"] + 10 * i + t) for t in range(spec["ntr"])])
        np.save(f"{out}/y_{i}.npy", y)
    truth = {f"{Fc+o:.3f}": float(np.log10(mfpt(G, D, Fc + o, spec["qs"], spec["qe"]))) for o in sorted(spec["qry"] + spec["obs"])}
    sp = {k: v for k, v in spec.items()}; sp["D"] = {k: float(v) for k, v in spec["D"].items()}
    json.dump({"forces": forces, "truth_log10_mfpt": truth, "qs": spec["qs"], "qe": spec["qe"], "spec": sp,
               "bounds": check_bounds(G, D)}, open(f"{out}/meta.json", "w"), indent=1)
    print(name, json.dumps(truth), check_bounds(G, D))

if __name__ == "__main__":
    for n in sys.argv[1:]:
        make(n, SPECS[n])

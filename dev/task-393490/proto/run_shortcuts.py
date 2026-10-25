import os; os.environ.setdefault("OPENBLAS_NUM_THREADS","1")
import numpy as np, json, sys
import shortcuts as sc
name = sys.argv[1]
meta = json.load(open(f"data_{name}/meta.json"))
forces = meta["forces"]; truth = meta["truth_log10_mfpt"]
QS, QE = (meta["qs"], meta["qe"]) if "qs" in meta else ((2.5, 9.5) if name == "C" else (3.0, 9.0))
ys = [np.load(f"data_{name}/y_{i}.npy") for i in range(3)]
Fc = forces[1]; Fq = [Fc+o for o in meta['spec']['qry']] if 'spec' in meta else [Fc-2.0, Fc+2.0]
tv = [truth[f"{F:.3f}"] for F in Fq]
res = {"bell": sc.bell(forces, ys, QS, QE, Fq)[0], "dhs": sc.dhs(forces, ys, QS, QE, Fq),
       "boltz_constD": sc.boltzmann_constD(forces, ys, QS, QE, Fq),
       "msm_0.25": sc.msm_rate_matrix(forces, ys, QS, QE, Fq, 0.25), "msm_0.5": sc.msm_rate_matrix(forces, ys, QS, QE, Fq, 0.5)}
for k, v in res.items():
    print(f"{name} {k:14s} errs {v[0]-tv[0]:+.3f} {v[1]-tv[1]:+.3f}")

"""Prototype v3b: Delta +dD, sigma_v scaled, larger n. Key variants on all six hidden specs."""
import sys, json, time
import pandas as pd
sys.path.insert(0, "dev/task-382828/provenance"); sys.path.insert(0, "dev/task-382828/evidence")
import generate_data as GD, variants as V
dD, svs, n, rep = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); names = sys.argv[5].split(",")
for spec, S0 in GD.HIDDEN.items():
    S = dict(S0); S["Delta"] = round(S0["Delta"] + dD, 2); S["sigma_v"] = round(S0["sigma_v"] * svs); S["n"] = n
    g = GD.simulate(S, seed=S["seed"] + 104729 * (rep + 21))
    gal = pd.DataFrame({k: g[k] for k in ("cz", "mag", "mag_err", "logw", "logw_err")}); meta = GD.survey_meta(S)
    for v in names:
        t = time.time(); a, b, _, _ = V.fit_variant(gal, meta, v)
        print(json.dumps(dict(spec=spec, Delta=S["Delta"], sv=S["sigma_v"], n=n, rep=rep, variant=v, err_zp=round(a - S["a"], 4), err_slope=round(b - S["b"], 3), sec=round(time.time() - t))), flush=True)

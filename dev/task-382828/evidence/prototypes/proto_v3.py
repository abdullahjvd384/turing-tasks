"""Prototype v3: stronger hidden type offset. Fits key variants on the six hidden specs with Delta raised."""
import sys, json, time
import pandas as pd
sys.path.insert(0, "dev/task-382828/provenance"); sys.path.insert(0, "dev/task-382828/evidence")
import generate_data as GD, variants as V
dscale = float(sys.argv[1]); rep = int(sys.argv[2]); names = sys.argv[3].split(",")
for spec, S0 in GD.HIDDEN.items():
    S = dict(S0); S["Delta"] = round(S0["Delta"] + dscale, 2)
    g = GD.simulate(S, seed=S["seed"] + 104729 * (rep + 11))
    gal = pd.DataFrame({k: g[k] for k in ("cz", "mag", "mag_err", "logw", "logw_err")}); meta = GD.survey_meta(S)
    for v in names:
        t = time.time(); a, b, _, _ = V.fit_variant(gal, meta, v)
        print(json.dumps(dict(spec=spec, Delta=S["Delta"], rep=rep, variant=v, err_zp=round(a - S["a"], 4), err_slope=round(b - S["b"], 3), sec=round(time.time() - t))), flush=True)

"""Prototype v4: smoother type-fraction transition (fe_w 0.10-0.14) on the v3 hidden specs; dev specs with a
mild mixture (Delta ~0.5). Reports (a, b) and scatter-quantile errors for each variant."""
import sys, json, time
import numpy as np, pandas as pd
sys.path.insert(0, "dev/task-382828/provenance"); sys.path.insert(0, "dev/task-382828/evidence"); sys.path.insert(0, "dev/task-382828/evidence/prototypes")
import generate_data as GD, proto_q as PQ

FEW_H = {"hidden_1": 0.10, "hidden_2": 0.12, "hidden_3": 0.10, "hidden_4": 0.14, "hidden_5": 0.12, "hidden_6": 0.13}
DEV_MILD = {"survey_1": (0.50, 0.12), "survey_2": (0.45, 0.13), "survey_3": (0.60, 0.11)}

if __name__ == "__main__":
    which = sys.argv[1]; rep = int(sys.argv[2]); names = sys.argv[3].split(",")
    if which == "hidden":
        specs = {k: {**S, "fe_w": FEW_H[k]} for k, S in GD.HIDDEN.items()}
    else:
        specs = {k: {**S, "Delta": DEV_MILD[k][0], "fe_w": DEV_MILD[k][1]} for k, S in GD.DEV.items()}
    for spec, S in specs.items():
        tq = PQ.truth_q(S)
        g = GD.simulate(S, seed=S["seed"] + 104729 * (rep + 41))
        gal = pd.DataFrame({k: g[k] for k in ("cz", "mag", "mag_err", "logw", "logw_err")}); meta = GD.survey_meta(S)
        for v in names:
            t = time.time(); a, b, q = PQ.fit_q(gal, meta, v); dq = q - tq
            print(json.dumps(dict(which=which, spec=spec, variant=v, err_zp=round(a - S["a"], 4), err_slope=round(b - S["b"], 3),
                                  err_q=np.round(dq, 3).tolist(), max_err_q=round(float(np.abs(dq).max()), 3),
                                  max_err_q27=round(float(np.abs(dq[1]).max()), 3), sec=round(time.time() - t))), flush=True)

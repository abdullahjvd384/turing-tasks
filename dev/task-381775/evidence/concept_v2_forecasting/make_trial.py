"""Build the concept-trial package for #381775 v2 (forecasting) and the hidden grading panels.

Writes:
  <sandbox>/{quick,careful}/data/history.csv          dev panel, weeks 0..311 (unit, week, exposure, count)
  .calib_tmp/fc775/hidden/panel_k/history.csv           hidden panel history (weeks 0..311)
  .calib_tmp/fc775/hidden/panel_k/future.npz            sealed weeks 312..415: counts, exposures, ceiling lp
"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import proto as P  # noqa: E402

HERE = Path(__file__).parent
SANDBOX = Path("C:/Users/abdul/fc_trials")
T_DEV, T = 312, 416
SETTING = dict(k_calm=50.0, k_turb=6.0, tau=0.06, p_cc=0.98, p_tt=0.94)
PANELS = {"dev": (101, {}), "panel_1": (201, {}), "panel_2": (202, dict(k_turb=5.0, tau=0.07)),
          "panel_3": (203, dict(k_calm=40.0, rho=0.8))}


def write_history(path, sim, T_end):
    path.parent.mkdir(parents=True, exist_ok=True)
    U = sim["y"].shape[0]
    with open(path, "w", newline="\n", encoding="utf-8") as fh:
        fh.write("unit,week,exposure,count\n")
        for t in range(T_end):
            for u in range(U):
                fh.write(f"{u},{t},{sim['E'][u, t]:.5f},{int(sim['y'][u, t])}\n")


def main():
    summary = {}
    for name, (seed, extra) in PANELS.items():
        setting = dict(SETTING, **extra)
        sim = P.simulate(np.random.default_rng(seed), T=T, **setting)
        par = sim["par"]
        Pm = np.array(par["P"])
        pi0 = (1 - Pm[0, 0]) / (2 - Pm[0, 0] - Pm[1, 1])
        if name == "dev":
            for x in ("quick", "careful"):
                write_history(SANDBOX / x / "data" / "history.csv", sim, T_DEV)
            continue
        d = HERE / "hidden" / name
        write_history(d / "history.csv", sim, T_DEV)
        lp = P.rbpf(sim["y"], sim["mu_nozshock"], par["rho"], par["tau"], np.array(par["k"]), Pm, pi0, 4000, seed, True, True)
        m0, kk = P.fit_nb_unit(sim["y"], sim["E"], T_DEV)
        lp_nb = P.nb_logpmf(sim["y"], m0, kk[:, None])
        np.savez(d / "future.npz", y=sim["y"][:, T_DEV:], E=sim["E"][:, T_DEV:], lp_ceiling=lp[:, T_DEV:])
        summary[name] = {"seed": seed, "setting": setting,
                         "nb_unit_gap": float((lp_nb[:, T_DEV:] - lp[:, T_DEV:]).mean())}
        print(name, summary[name], flush=True)
    (HERE / "hidden" / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

"""Concept-trial v2b package for #381775: menu of structures, different combination per panel."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import model as Mo  # noqa: E402
import probe as Pb  # noqa: E402

HERE = Path(__file__).parent
SANDBOX = Path("C:/Users/abdul/fc2_trials")
T_DEV, T = 312, 416
F = {"regimes": dict(k_calm=50.0, k_turb=10.0, p_cc=0.98, p_tt=0.93),
     "common": dict(rho=0.85, tau=0.075),
     "groups": dict(G=3, rho=0.85, tau=0.09),
     "levels": dict(h=0.003, sd=0.12)}
PANELS = {
    "dev_1": (301, ["regimes", "common"]), "dev_2": (302, ["groups"]), "dev_3": (303, ["levels"]),
    "panel_1": (401, ["regimes"]), "panel_2": (402, ["common"]), "panel_3": (403, ["groups"]),
    "panel_4": (404, ["levels"]), "panel_5": (405, ["regimes", "groups"]), "panel_6": (406, ["common", "levels"]),
}


def write_history(path, sim, T_end):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="\n", encoding="utf-8") as fh:
        fh.write("unit,week,exposure,count\n")
        for t in range(T_end):
            for u in range(sim["y"].shape[0]):
                fh.write(f"{u},{t},{sim['E'][u, t]:.5f},{int(sim['y'][u, t])}\n")


def main():
    summary = {}
    for name, (seed, feats) in PANELS.items():
        sim = Mo.simulate(np.random.default_rng(seed), T=T, **{f: F[f] for f in feats})
        if name.startswith("dev"):
            for s in ("quick", "careful"):
                write_history(SANDBOX / s / "data" / f"{name}.csv", sim, T_DEV)
            continue
        d = HERE / "hidden" / name
        write_history(d / "history.csv", sim, T_DEV)
        lc = Pb.ceiling(sim, sim["spec"], M=3000, seed=seed)
        lnb = Pb.nb_unit(sim["y"], sim["E"], T_DEV)
        np.savez(d / "future.npz", y=sim["y"][:, T_DEV:], E=sim["E"][:, T_DEV:], lp_ceiling=lc[:, T_DEV:])
        summary[name] = {"features": feats, "natural_nb_gap": round(float((lnb[:, T_DEV:] - lc[:, T_DEV:]).mean()), 4),
                         "max_count": int(sim["y"].max())}
        print(name, summary[name], flush=True)
    (HERE / "hidden" / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

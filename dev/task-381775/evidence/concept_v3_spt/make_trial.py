"""Concept-trial package for #381775 v3 (SPT anomalous exponent), 381774-style: one artefact per hidden set."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import est2 as E2  # noqa: E402
import gen as Ge   # noqa: E402

HERE = Path(__file__).parent
SANDBOX = Path("C:/Users/abdul/spt_trials")
DT, F, N = 0.02, 0.8, 600
SETS = {
    "dev_1": (501, 0.7, {}), "dev_2": (502, 1.2, {"drift": dict(amp=0.05, period=4.0)}),
    "dev_3": (503, 0.5, {"confine": dict(lam=3.0)}),
    "hidden_1": (601, 1.3, {"confine": dict(lam=2.5)}), "hidden_2": (602, 0.5, {"drift": dict(amp=0.05, period=4.0)}),
    "hidden_3": (603, 0.9, {"bleach": dict(tau=60.0)}), "hidden_4": (604, 1.4, {"blink": dict(p=0.2)}),
    "hidden_5": (605, 0.4, {}), "hidden_6": (606, 0.8, {"confine": dict(lam=4.0)}),
}


def write(folder, trajs):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "tracks.csv", "w", newline="\n", encoding="utf-8") as fh:
        fh.write("track,frame,x,y\n")
        for i, idx, x, y in trajs:
            for j, a, b in zip(idx, x, y):
                fh.write(f"{i},{int(j)},{a:.5f},{b:.5f}\n")
    (folder / "meta.json").write_text(json.dumps({"frame_interval_s": DT, "exposure_s": round(F * DT, 6)}))


def main():
    truth = {}
    for name, (seed, alpha, nu) in SETS.items():
        tr = Ge.dataset(np.random.default_rng(seed), alpha, N=N, dt=DT, f=F, **nu)
        if name.startswith("dev"):
            for s in ("quick", "careful"):
                write(SANDBOX / s / "data" / name, tr)
        else:
            write(HERE / "hidden" / name, tr)
            truth[name] = {"alpha": alpha, "artefact": list(nu) or ["none"], "reference_err": round(E2.reference(tr, DT, F) - alpha, 4)}
            print(name, truth[name], flush=True)
    (HERE / "hidden" / "truth.json").write_text(json.dumps(truth, indent=1))


if __name__ == "__main__":
    main()

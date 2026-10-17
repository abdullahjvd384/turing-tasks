"""Check that every generated dataset of #381774 satisfies the bounds the instruction discloses:
Z standard deviation <= 0.6; corr(Z_t, Z_{t+d}) >= 1 - 0.01 d^2 for every lag d (trading days);
microstructure-noise s.d. <= 4e-4 on the log-price scale on every day; average jump rate <= 0.25 per
trading day. Z is a Gaussian-kernel smoothing of daily white-noise knots (generate_data.py), so its
correlation is evaluated from the kernel itself at minute lags and at every offset within a day.
usage: python identifiability_bounds.py   (writes logs/identifiability.log)"""
import sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "provenance"), str(HERE.parents[1] / "tests")]
import generate_data as G  # noqa: E402

j = np.arange(-400, 401)
out, ok = [], True
out.append("dataset              Z sd (<=0.6)  max (1-corr)/d^2 (<=0.01)  max noise sd (<=4e-4)  jump rate (<=0.25)")
for name, s in G.SPECS.items():
    worst = 0.0
    if s["z_sd"] > 0:
        w = s["z_w"]
        for t0 in np.linspace(0, 1, 9):
            a = np.exp(-((t0 - j) / w) ** 2 / 2)
            for d in np.concatenate([np.arange(1, 391) / 390, np.arange(1.0, 60.0, 0.25)]):
                b = np.exp(-((t0 + d - j) / w) ** 2 / 2)
                worst = max(worst, (1 - a @ b / np.sqrt((a @ a) * (b @ b))) / d ** 2)
    noise = s["omega"] * np.exp(s["om_hw"])
    good = s["z_sd"] <= 0.6 and worst <= 0.01 and noise <= 4e-4 and s["lam_jump"] <= 0.25
    ok &= good
    out.append(f"{name:20s} {s['z_sd']:12.2f}  {worst:24.5f}  {noise:21.2e}  {s['lam_jump']:17.2f}  {'ok' if good else 'VIOLATED'}")
out.append("")
out.append("Z increment-variance bound at every lag d: 2 * 0.6^2 * 0.01 * d^2 = 0.0072 d^2; at 30 minutes "
           "(d = 1/13 day): 4.3e-05.")
out.append("ALL BOUNDS HOLD" if ok else "SOME BOUNDS VIOLATED")
text = "\n".join(out)
print(text)
(HERE / "logs").mkdir(exist_ok=True)
(HERE / "logs" / "identifiability.log").write_text(text + "\n", encoding="utf-8")
sys.exit(0 if ok else 1)

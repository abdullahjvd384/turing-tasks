"""Numbers behind the README's Physical premise table and Reference approximations, computed from the generator's
SPECS and ground_truth.json (no fitting). usage: python premise_facts.py <task_dir>  (prints the record)"""
import json
import sys
from pathlib import Path

import numpy as np

TASK = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(TASK / "tests"))
sys.dont_write_bytecode = True
import generate_data as G  # noqa: E402

L = G.L_CUT
TRUTH = json.loads((TASK / "tests/data/ground_truth.json").read_text())
HID = {k: v for k, v in G.SPECS.items() if k.startswith("hidden/")}


def quant(c, g, q):
    z = 1.0 - (1.0 + L / c) ** (-g)
    return c * ((1.0 - q * z) ** (-1.0 / g) - 1.0)


def share_beyond(c, g, s):
    z = 1.0 - (1.0 + L / c) ** (-g)
    return 1.0 - (1.0 - (1.0 + s / c) ** (-g)) / z


print("Per hidden set: kernel median and 90 % delay (s), share of delays beyond 60 s and 100 s; occurred and logged errors per")
print("night and per hour; unlogged errors per 20-s block on average; outage minutes per night on average.")
for name, sp in HID.items():
    key = "hidden_" + name.split("_")[-1]
    tr = TRUTH[key]
    c, g = sp["c"], sp["g"]
    occ, log = tr["n_occurred"] / 30, tr["n_logged"] / 30
    unl = (tr["n_occurred"] - tr["n_logged"]) / (30 * G.SESSION) * 20.0
    rows = (TASK / "tests" / "data" / key / "hidden_outages.csv").read_text().splitlines()[1:]
    outage = sum(float(b) - float(a) for a, b in (r.split(",") for r in rows)) / 30 / 60
    print(f"{key}: median {quant(c, g, .5):5.1f} q90 {quant(c, g, .9):5.1f} beyond60 {share_beyond(c, g, 60):.3f} "
          f"beyond100 {share_beyond(c, g, 100):.3f} | per night occurred {occ:4.0f} logged {log:4.0f} | per hour occurred "
          f"{occ / 8:4.0f} logged {log / 8:3.0f} | unlogged per 20-s block {unl:.2f} | outage min/night "
          f"{outage:5.2f}")
print()
print("Level, by form. jump/semi: share of the reference's 30-s (and the variant's 15-s) steps that contain a level change, 1 - exp(-step/dwell)")
print("for jump, step/dwell for semi. ou: log-sd of the generator's 5-s increment and of the change over 15 s and 30 s;")
print("correlation of log L over 30 s; level sd/mean and one-minute correlation (level_facts).")
for name, sp in HID.items():
    key = "hidden_" + name.split("_")[-1]
    ratio, corr = G.level_facts(sp)
    if sp["lev_form"] == "ou":
        sd, tau = sp["lev_sd"], sp["tau"]
        inc = lambda h: sd * np.sqrt(2.0 * (1.0 - np.exp(-h / tau)))
        one = sd * np.sqrt(1.0 - np.exp(-2.0 * 5.0 / tau))
        print(f"{key}: ou tau {tau} log-sd {sd}: 5-s innovation log-sd {one:.3f}; log-level change sd over 5 s {inc(5):.3f}, 15 s {inc(15):.3f}, "
              f"30 s {inc(30):.3f}; corr(log L, 30 s) {np.exp(-30 / tau):.3f}; sd/mean {ratio:.3f} corr1min {corr:.3f}")
    elif sp["lev_form"] == "jump":
        d = sp["dwell"]
        print(f"{key}: jump dwell {d}: steps with a change 30 s {1 - np.exp(-30 / d):.3f}, 15 s {1 - np.exp(-15 / d):.3f}; sd/mean {ratio:.3f} corr1min {corr:.3f}")
    else:
        d = sp["dwell"]
        print(f"{key}: semi dwell {d} shape {sp['shape']}: steps with a renewal 30 s {30 / d:.3f}, 15 s {15 / d:.3f}; sd/mean {ratio:.3f} corr1min (stationary) {corr:.3f}")
print()
all_m = [x for s in HID.values() for x in s["m"]]
all_d = [x for s in HID.values() for x in s["depth"]]
all_k = [x for s in HID.values() for x in s["skew"]]
offd = [s["A"][i][j] for s in HID.values() for i in range(3) for j in range(3) if i != j]
diag = [s["A"][i][i] for s in HID.values() for i in range(3)]
print(f"hidden ranges: m {min(all_m)}-{max(all_m)} /s; depth {min(all_d)}-{max(all_d)}; skew {min(all_k)}-{max(all_k)}; diagonal A {min(diag)}-{max(diag)}; "
      f"off-diagonal A {min(offd)}-{max(offd)}; spectral radius {min(t['spectral_radius'] for t in TRUTH.values()):.3f}-{max(t['spectral_radius'] for t in TRUTH.values()):.3f}; "
      f"outage share {min(s['outage_frac'] for s in HID.values())}-{max(s['outage_frac'] for s in HID.values())}")
print("seeds: development", [G.SPECS[k]["seed"] for k in G.SPECS if k.startswith("dev/")], "hidden", [s["seed"] for s in HID.values()])

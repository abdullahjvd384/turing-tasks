"""Measured facts of generated datasets for the physical-premise table.

usage: python premise_facts.py SPEC_MODULE DIR_GLOB...   (each DIR holds calls.csv, cause.npy, truth.json; the
       spec name is the basename of DIR up to the first '_' if the module has it)
"""
import glob
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import gen  # noqa: E402

DAY = 86400.0


def kernel_q(c, g, q):
    z = 1.0 - (1.0 + gen.KW / c) ** (-g)
    return gen.LAT + c * ((1.0 - q * z) ** (-1.0 / g) - 1.0)


def facts(d, sp):
    ev = pd.read_csv(f"{d}/calls.csv"); cz = np.load(f"{d}/cause.npy"); tr = json.load(open(f"{d}/truth.json"))
    t = ev.time.values; s = ev.species.values; x = ev.peak_khz.values
    nd = gen.N_DAYS
    h = (t % DAY) / 3600.0
    sr, ss = sp["day"]["sr"], sp["day"]["ss"]
    dayl = (h >= sr) & (h < ss)
    al = cz == 1
    at = t[al]
    out = {}
    out["calls"] = int(len(t))
    out["calls_per_species_per_day"] = [round(float((s == i).sum()) / nd, 1) for i in range(3)]
    out["daylight_rate_per_min"] = [round(float(((s == i) & dayl).sum()) / (nd * (ss - sr) * 60.0), 2) for i in range(3)]
    out["share_outside_daylight"] = round(float((~dayl).mean()), 4)
    out["share_night_17_07"] = round(float(((h >= 17.0) | (h < 7.0)).mean()), 4)
    out["peak_hour_share"] = int(np.argmax(np.bincount(h.astype(int), minlength=24)))
    out["alarms"] = int(al.sum())
    out["alarms_per_daylight_hour"] = round(float(al.sum()) / (nd * (ss - sr)), 2)
    out["alarms_outside_daylight"] = int((al & ~dayl).sum())
    # silence exposure on a 10-s grid over daylight
    g = np.arange(0, nd * DAY, 10.0)
    gh = (g % DAY) / 3600.0
    gd = (gh >= sr) & (gh < ss)
    ph = gen.phi_at(g[gd], at, sp["sil"])
    out["daylight_share_phi_below_0.5"] = round(float((ph < 0.5).mean()), 3)
    out["daylight_mean_phi"] = round(float(ph.mean()), 3)
    u = np.linspace(0, gen.SPAN, 4801)
    psi = gen.psi(np.maximum(u, 1e-9), sp["sil"])
    out["psi0"] = sp["sil"]["psi0"]
    out["deficit_s"] = round(float(np.trapz(1.0 - psi, u)), 1)
    out["half_recovery_s"] = round(float(u[np.argmax(psi >= 0.5 + 0.5 * sp["sil"]["psi0"])]), 1)
    out["psi_at_300s"] = round(float(gen.psi(300.0, sp["sil"])), 3)
    gaps = np.diff(at)
    out["alarm_gap_median_s"] = round(float(np.median(gaps)), 1)
    out["alarms_within_480s_of_previous"] = round(float((gaps < gen.SPAN).mean()), 3)
    band = (x >= gen.ALARM_LO) & (x <= gen.REG_HI)
    out["regular_calls_in_alarm_band"] = [int(((~al) & band & (s == i)).sum()) for i in range(3)]
    out["alarm_calls_in_band_share"] = round(float((al & band).sum() / max(al.sum(), 1)), 3)
    out["alarm_mark_range"] = [float(x[al].min()), float(x[al].max())]
    out["regular_mark_range"] = [float(x[~al].min()), float(x[~al].max())]
    out["answer_delay_q50_q90_q99_s"] = [[round(kernel_q(c, gg, q), 2) for q in (.5, .9, .99)]
                                        for c, gg in zip(sp["c"], sp["g"])]
    A = np.asarray(sp["A"])
    out["column_sums"] = np.round(A.sum(0), 3).tolist()
    out["spectral_radius"] = round(tr["spectral_radius"], 3)
    out["response_fraction"] = np.round(tr["response_fraction"], 3).tolist()
    out["alarm_fraction"] = np.round(tr["alarm_fraction"], 4).tolist()
    # busiest 10 min per species (calls per minute)
    mx = []
    for i in range(3):
        ti = t[s == i]
        k = np.searchsorted(ti, ti + 600.0)
        mx.append(round(float((k - np.arange(len(ti))).max()) / 10.0, 1))
    out["max_10min_rate_per_min"] = mx
    # shortest gap between consecutive calls of a species
    out["min_gap_same_species_s"] = [round(float(np.diff(t[s == i]).min()), 3) for i in range(3)]
    out["share_same_species_gap_below_0.3s"] = [round(float((np.diff(t[s == i]) < 0.3).mean()), 4) for i in range(3)]
    return out


if __name__ == "__main__":
    mod = importlib.import_module(sys.argv[1])
    for pat in sys.argv[2:]:
        for d in sorted(glob.glob(pat)):
            name = Path(d).name.split("_")[0] if Path(d).name.split("_")[0] in mod.SPECS else Path(d).name
            print(Path(d).name, json.dumps(facts(d, mod.SPECS[name])))

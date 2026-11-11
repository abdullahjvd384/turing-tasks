"""Measured facts of generated datasets (physical-premise table, README, instruction bounds).

usage: python premise_facts.py DIR...     each DIR has calls.csv, truth.json (with "spec") and optionally cause.npy
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks" / "task-393448" / "tests"))
import generate_data as G  # noqa: E402

DAY = 86400.0


def delay_quantile(c, g, q):
    z = 1.0 - (1.0 + G.KW / c) ** (-g)
    return G.LATENCY + c * ((1.0 - q * z) ** (-1.0 / g) - 1.0)


def facts(d):
    ev = pd.read_csv(Path(d) / "calls.csv")
    tr = json.load(open(Path(d) / "truth.json"))
    sp = tr["spec"]
    t = ev.time.values; s = ev.species.values; x = ev.peak_khz.values
    dayi = np.floor(t / DAY).astype(int)
    h = (t - dayi * DAY) / 3600.0
    sr, ss, cd, ck = G.sun_hours(dayi)
    light = (h >= sr) & (h < ss)
    f = {"calls": int(len(t)), "seed": tr["seed"], "offset": tr.get("seed_offset", 0)}
    f["outside_civil_twilight"] = int(((h < cd) | (h >= ck)).sum())
    f["share_in_civil_twilight_not_daylight"] = round(float((~light).mean()), 4)
    f["per_label_per_day"] = [round(float((s == i).sum()) / G.N_DAYS, 1) for i in range(3)]
    dl = G.sun_hours(np.arange(G.N_DAYS))
    f["daylight_h_range"] = [round(float((dl[1] - dl[0]).min()), 2), round(float((dl[1] - dl[0]).max()), 2)]
    f["sunrise_range"] = [round(float(dl[0].min()), 3), round(float(dl[0].max()), 3)]
    f["sunset_range"] = [round(float(dl[1].min()), 3), round(float(dl[1].max()), 3)]
    tot_light_min = float(np.sum(dl[1] - dl[0])) * 60.0
    f["daylight_rate_per_min"] = [round(float(((s == i) & light).sum()) / tot_light_min, 2) for i in range(3)]
    # time-of-day shape: largest / smallest within any 15 min inside civil twilight (fine grid, one day each)
    worst = 0.0
    for day in (0, 12, 23):
        tt = day * DAY + np.arange(0.0, DAY, 5.0)
        act = G.active(tt)
        for i in range(3):
            v = G.call_shape(tt, sp, i)
            idx = np.nonzero(act)[0]
            for k in range(idx[0], idx[-1] - 180, 12):
                seg = v[k:k + 180]
                if seg.min() > 0:
                    worst = max(worst, seg.max() / seg.min())
    f["max_15min_shape_ratio_in_twilight_window"] = round(worst, 3)
    u = np.linspace(1e-6, G.SPAN, 9001)
    p = G.recovery(u, sp["sil"])
    f["psi0"] = sp["sil"]["psi0"]
    f["psi_at_30s"] = round(float(G.recovery(30.0, sp["sil"])), 3)
    f["deficit_s"] = round(tr["silence_deficit"], 1)
    f["half_recovery_s"] = round(float(u[np.argmax(p >= 0.5 + 0.5 * sp["sil"]["psi0"])]), 1)
    f["psi_at_600s"] = round(float(G.recovery(600.0, sp["sil"])), 3)
    f["answer_delay_q50_q90_q99_s"] = [[round(delay_quantile(c, g, q), 2) for q in (.5, .9, .99)]
                                      for c, g in zip(sp["c"], sp["g"])]
    A = np.asarray(sp["A"])
    f["column_sums"] = np.round(A.sum(0), 3).tolist()
    f["min_diag_over_offdiag_in_column"] = round(float(min(A[j, j] / A[i, j] for j in range(3) for i in range(3)
                                                           if i != j and A[i, j] > 0)), 2)
    f["spectral_radius"] = round(tr["spectral_radius"], 4)
    f["response_fraction"] = np.round(tr["response_fraction"], 3).tolist()
    f["alarm_share"] = round(tr["alarm_share"], 4)
    f["seet_calls"] = tr["n_seet"]
    f["encounters"] = tr["n_encounters"]
    f["seet_per_encounter"] = round(tr["n_seet"] / tr["n_encounters"], 2)
    f["encounters_per_daylight_hour"] = round(tr["n_encounters"] / (tot_light_min / 60.0), 2)
    f["level"] = sp["level"]
    if (Path(d) / "cause.npy").exists():
        cz = np.load(Path(d) / "cause.npy")
        al = cz == 1
        at = t[al]
        band = (x >= G.SEET[0]) & (x <= G.REG[1])
        f["regular_mark_range_khz"] = [float(x[~al].min()), float(x[~al].max())]
        f["seet_mark_range_khz"] = [float(x[al].min()), float(x[al].max())]
        f["regular_calls_in_overlap_band"] = [int((~al & band & (s == i)).sum()) for i in range(3)]
        f["seet_in_overlap_band_share"] = round(float((al & band).sum() / al.sum()), 4)
        f["seet_above_regular_top"] = int((al & (x > G.REG[1])).sum())
        f["in_band_seet_share"] = round(float((al & band).sum() / band.sum()), 4)
        g = np.arange(0, G.N_DAYS * DAY, 10.0)
        gl = np.zeros(len(g), bool)
        gd = np.floor(g / DAY).astype(int); gh = (g - gd * DAY) / 3600.0
        gsr, gss, _, _ = G.sun_hours(gd)
        gl = (gh >= gsr) & (gh < gss)
        ph = G.silence_at(g[gl], at, sp["sil"])
        f["daylight_mean_phi"] = round(float(ph.mean()), 3)
        f["daylight_share_phi_below_half"] = round(float((ph < 0.5).mean()), 3)
        gaps = np.diff(at)
        f["seet_gap_below_3s_share"] = round(float((gaps <= 3.0).mean()), 3)
    mx = []
    for i in range(3):
        ti = t[s == i]
        k = np.searchsorted(ti, ti + 600.0)
        mx.append(round(float((k - np.arange(len(ti))).max()) / 10.0, 1))
    f["max_10min_rate_per_min"] = mx
    f["share_same_label_gap_below_0.1s"] = [round(float((np.diff(t[s == i]) < 0.1).mean()), 4) for i in range(3)]
    return f


if __name__ == "__main__":
    for d in sys.argv[1:]:
        print(Path(d).name, json.dumps(facts(d)))

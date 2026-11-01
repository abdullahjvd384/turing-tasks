"""Facts behind every data statement of instruction.md, measured from tests/generate_data.py (specs) and the generated
files. usage: python facts.py <task_dir> [<generated_dir>]   (generated_dir: output of generate_data.py; default task_dir)
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

task = Path(sys.argv[1]); gen = Path(sys.argv[2]) if len(sys.argv) > 2 else task
spec = importlib.util.spec_from_file_location("gd", task / "tests" / "generate_data.py")
gd = importlib.util.module_from_spec(spec); spec.loader.exec_module(gd)

print("== specs")
worst_ratio = 0.0
for name, s in gd.SPECS.items():
    tau = np.linspace(0, gd.BLOCK, 120001)
    r = 0.0
    for i in range(gd.D):
        v = gd.shape(tau, s["depth"][i], s["skew"][i])
        assert v.min() > 0
        w = 10000  # 10 s window in samples of 1 ms
        for a in range(0, len(tau) - w, 250):
            seg = v[a:a + w + 1]
            r = max(r, seg.max() / seg.min())
    worst_ratio = max(worst_ratio, r)
    u = np.linspace(0, 2000, 20001); sd = s["lev_sd"]
    if s.get("level") == "ou":
        rr = np.exp(-u / s["dwell"]); corr = (np.exp(sd * sd * rr) - 1) / (np.exp(sd * sd) - 1)
    else:
        corr = np.exp(-u / s["dwell"])
    corr_ok = bool(np.all(corr >= 1 - u / 420 - 1e-12))
    cv = float(np.sqrt(np.exp(sd * sd) - 1))   # lognormal marginal (both level forms): sd / mean
    A = np.asarray(s["A"])
    if s["form"] == "count":
        horizon = max(p["W"] for p in s["dep"])
    else:
        horizon = max(p["T"] for p in s["dep"])
    print(f"{name:18s} form={s['form']:9s} rho={max(abs(np.linalg.eigvals(A))):.3f} c=[{min(s['c'])},{max(s['c'])}] "
          f"g=[{min(s['g'])},{max(s['g'])}] dwell={s['dwell']} (>=420: {s['dwell'] >= 420}) recovery horizon={horizon} ms "
          f"(<=500: {horizon <= 500}) shape 10-s max/min={r:.3f} art_frac={s['art_frac']} level={s.get('level', 'jump')} corr bound ok={corr_ok} level sd/mean={cv:.3f} (<=0.9: {cv <= 0.9})")
print(f"worst within-10-s shape ratio over all specs: {worst_ratio:.3f}")

print("== generated files")
counts = {}
for kind, base, prefix in (("dev", gen / "environment" / "data", ""), ("hidden", gen / "tests" / "data", "hidden_")):
    for d in sorted(base.glob("dataset_*" if kind == "dev" else "hidden_*")):
        sp = np.loadtxt(d / f"{prefix}spikes.csv", delimiter=",", skiprows=1)
        bl = np.loadtxt(d / f"{prefix}blocks.csv", delimiter=",", skiprows=1)
        ar = np.loadtxt(d / f"{prefix}artifacts.csv", delimiter=",", skiprows=1, ndmin=2)
        t = sp[:, 0]; c = sp[:, 1].astype(int)
        assert np.all(np.diff(t) >= 0), "unsorted"
        assert set(np.unique(c)) <= {0, 1, 2}
        assert np.allclose(bl[:, 1], np.arange(24) * 150000.0) and np.allclose(bl[:, 2] - bl[:, 1], 120000.0)
        inb = np.zeros(len(t), bool)
        for _, a, b in bl:
            inb |= (t >= a) & (t < b)
        assert inb.all(), "spike outside blocks"
        ina = np.zeros(len(t), bool)
        for a, b in ar:
            ina |= (t >= a) & (t < b)
        assert not ina.any(), "spike inside artifact"
        # every artifact inside a block
        for a, b in ar:
            k = int(a // 150000.0)
            assert bl[k, 1] <= a < b <= bl[k, 2]
        dur = ar[:, 1] - ar[:, 0]
        edge_gap = min(min(a - bl[int(a // 150000.0), 1], bl[int(a // 150000.0), 2] - b) for a, b in ar)
        silent = []
        for j in range(3):
            tj = t[c == j]
            silent.append(float((np.diff(np.r_[-1e9, tj]) >= 500).mean()))
        n_sil = [int(round(silent[j] * (c == j).sum())) for j in range(3)]
        rec_time = 24 * 120000 - dur.sum()
        rates = [float((c == j).sum() / rec_time * 1000) for j in range(3)]
        res = np.round(t * 1000) / 1000
        counts[d.name if kind == "hidden" else f"dev_{d.name}"] = len(t)
        print(f"{kind:6s} {d.name:10s} spikes={len(t):6d} by neuron={np.bincount(c, minlength=3).tolist()} artifacts={len(ar):3d} "
              f"length {dur.min():.0f}-{dur.max():.0f} ms share={dur.sum() / (24 * 120000):.3f} min gap to block edge={edge_gap:.0f} ms "
              f"ms-res ok={np.allclose(res, t)}")
        print(f"       recorded rate per neuron (Hz) {np.round(rates, 2).tolist()}; share of spikes with no own recorded spike in "
              f"the preceding 500 ms {np.round(silent, 3).tolist()} = {n_sil} spikes")
dev = [v for k, v in counts.items() if k.startswith("dev_")]
hid = [v for k, v in counts.items() if not k.startswith("dev_")]
print(f"hidden spikes {min(hid)}-{max(hid)}; dev {min(dev)}-{max(dev)}; max hidden / max dev = {max(hid) / max(dev):.3f}")
gt = json.loads((gen / "tests" / "data" / "ground_truth.json").read_text())
for k, v in gt.items():
    print(f"{k}: rho={v['spectral_radius']:.3f} rho_eff={v['effective_spectral_radius']:.3f} mean eff={np.round(v['mean_efficacy_at_spikes'], 3).tolist()} "
          f"min eff={v['min_efficacy']:.3f} f={np.round(v['evoked_fraction'], 3).tolist()}")

"""Facts behind every data statement of instruction.md and every number of the README Physical premise table (v1.2),
measured from tests/generate_data.py (SPECS) and the generated files.
usage: python facts.py <task_dir> [<generated_dir>]   (generated_dir: output of generate_data.py; default task_dir)
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

task = Path(sys.argv[1]); gen = Path(sys.argv[2]) if len(sys.argv) > 2 else task
spec = importlib.util.spec_from_file_location("gd", task / "tests" / "generate_data.py")
gd = importlib.util.module_from_spec(spec); spec.loader.exec_module(gd)


def filter_stats(d, tau):
    s = np.linspace(0, gd.L_CUT, 400001)
    g = np.where(s >= d, (s - d) * np.exp(-(s - d) / tau), 0.0)
    F = np.cumsum(g); F /= F[-1]
    half = g >= g.max() / 2
    return d + tau, s[half][-1] - s[half][0], 1 - F[np.searchsorted(s, 50.0)], s[np.searchsorted(F, 0.5)]


print(f"== model constants: filter support {gd.L_CUT} ms, refractory {gd.REFR} ms, recovery to full excitability at {gd.RECOV} ms, time grid {gd.GRID} ms")
print("== specs")
worst_ratio = 0.0; pk, fw, tail, med = [], [], [], []
for name, s in gd.SPECS.items():
    tau_ = np.linspace(0, gd.BLOCK, 120001); r = 0.0
    for i in range(gd.D):
        v = gd.shape(tau_, s["depth"][i], s["skew"][i]); assert v.min() > 0
        for a in range(0, len(tau_) - 10000, 250):
            seg = v[a:a + 10001]; r = max(r, seg.max() / seg.min())
    worst_ratio = max(worst_ratio, r)
    u = np.linspace(0, 2000, 20001); sd = s["lev_sd"]
    corr = ((np.exp(sd * sd * np.exp(-u / s["dwell"])) - 1) / (np.exp(sd * sd) - 1)) if s.get("level") == "ou" else np.exp(-u / s["dwell"])
    corr_ok = bool(np.all(corr >= 1 - u / 420 - 1e-12)); cv = float(np.sqrt(np.exp(sd * sd) - 1))
    A = np.asarray(s["A"]); rho = max(abs(np.linalg.eigvals(A)))
    offshare = 1 - np.trace(A) / A.sum()
    horizon = max(p["W"] for p in s["dep"]) if s["form"] == "count" else max(p["T"] for p in s["dep"])
    # recovery of a single spike's deficit: resource refills linearly at 1/T per ms, so a deficit U takes U T;
    # age factors take T; the count form returns in one step after W
    rec1 = [p["W"] for p in s["dep"]] if s["form"] == "count" else [p["U"] * p["T"] for p in s["dep"]] if s["form"] == "resource" else [p["T"] for p in s["dep"]]
    half_rec = (f"single-spike deficit: step at W = {min(rec1):.0f}-{max(rec1):.0f} ms" if s["form"] == "count"
                else f"single-spike deficit recovered in {min(rec1):.0f}-{max(rec1):.0f} ms, half in {min(rec1) / 2:.0f}-{max(rec1) / 2:.0f} ms")
    for j in range(3):
        a_, b_, c_, d_ = filter_stats(s["lat"][j], s["tau"][j]); pk.append(a_); fw.append(b_); tail.append(c_); med.append(d_)
    print(f"{name:18s} form={s['form']:9s} rho={rho:.3f} diag {np.diag(A).min():.2f}-{np.diag(A).max():.2f} offdiag max {A[~np.eye(3, dtype=bool)].max():.2f} "
          f"offdiag share {offshare:.2f} lat=[{min(s['lat'])},{max(s['lat'])}] tau=[{min(s['tau'])},{max(s['tau'])}] dwell={s['dwell']} "
          f"level={s.get('level', 'jump')} corr bound ok={corr_ok} sd/mean={cv:.3f} recovery horizon={horizon} ms (<=500: {horizon <= 500}) "
          f"{half_rec} shape 10-s max/min={r:.3f} art_frac={s['art_frac']}")
print(f"worst within-10-s shape ratio: {worst_ratio:.3f}")
print(f"filters over all specs: peak {min(pk):.2f}-{max(pk):.2f} ms, half-width {min(fw):.2f}-{max(fw):.2f} ms, "
      f"median delay {min(med):.2f}-{max(med):.2f} ms, mass beyond 50 ms at most {max(tail):.5f}")

print("== generated files (cascade = maximal run of spikes of any neuron with successive gaps <= 20 ms)")
counts = {}; agg = []
gt = json.loads((gen / "tests" / "data" / "ground_truth.json").read_text())
dvp = gen / "dev_truth.json"
dv = json.loads(dvp.read_text()) if dvp.exists() else {}
for kind, base, prefix in (("dev", gen / "environment" / "data", ""), ("hidden", gen / "tests" / "data", "hidden_")):
    for d in sorted(base.glob("dataset_*" if kind == "dev" else "hidden_*")):
        sp = np.loadtxt(d / f"{prefix}spikes.csv", delimiter=",", skiprows=1)
        bl = np.loadtxt(d / f"{prefix}blocks.csv", delimiter=",", skiprows=1)
        ar = np.loadtxt(d / f"{prefix}artifacts.csv", delimiter=",", skiprows=1, ndmin=2)
        t = sp[:, 0]; c = sp[:, 1].astype(int)
        assert np.all(np.diff(t) >= 0) and set(np.unique(c)) <= {0, 1, 2}
        assert np.allclose(bl[:, 1], np.arange(24) * 150000.0) and np.allclose(bl[:, 2] - bl[:, 1], 120000.0)
        assert np.allclose(np.round(t / 0.05) * 0.05, t), "time grid"
        for a, b in ar:
            k = int(a // 150000.0); assert bl[k, 1] + 1000 <= a < b <= bl[k, 2] - 1000
            assert not np.any((t >= a) & (t < b))
        dur = ar[:, 1] - ar[:, 0]; rec_time = 24 * 120000 - dur.sum()
        isi = np.concatenate([np.diff(t[c == j]) for j in range(3)]); isi = isi[isi < 30000]
        rates = [float((c == j).sum() / rec_time * 1000) for j in range(3)]
        silent = [float((np.diff(np.r_[-1e9, t[c == j]]) >= 500).mean()) for j in range(3)]
        n_sil = [int(round(silent[j] * (c == j).sum())) for j in range(3)]
        gaps = np.diff(t); brk = np.r_[0, np.flatnonzero(gaps > 20.0) + 1, len(t)]
        sizes = np.diff(brk); multi = [set(c[brk[q]:brk[q + 1]]) for q in range(len(sizes)) if sizes[q] >= 2]
        all3 = np.mean([len(m) == 3 for m in multi]) if multi else 0.0
        truth = gt.get(d.name) or dv.get(d.name, {})
        loss = truth.get("n_refractory_losses", float("nan")) / max(1, truth.get("n_recorded", 0) + truth.get("n_unrecorded", 0) + truth.get("n_refractory_losses", 0))
        counts[(kind, d.name)] = len(t)
        agg.append((min(rates), max(rates), isi.min(), np.mean(isi < 5), np.mean(isi < 10), loss, sizes.mean(), sizes.max(), all3, min(silent), max(silent), min(n_sil), max(n_sil), kind))
        print(f"{kind:6s} {d.name:10s} spikes={len(t):6d} rates {min(rates):.2f}-{max(rates):.2f} Hz, min interval {isi.min():.2f} ms, "
              f"intervals <5 ms {np.mean(isi < 5):.3f} <10 ms {np.mean(isi < 10):.3f}, refractory losses {loss:.3f}, "
              f"cascades mean {sizes.mean():.2f} max {sizes.max()} spikes (all three neurons in {all3:.2f} of multi-spike cascades), "
              f"silent-500-ms share {np.round(silent, 3).tolist()} = {n_sil} spikes, artifacts {len(ar)} of {dur.min():.0f}-{dur.max():.0f} ms "
              f"({dur.sum() / (24 * 120000):.3f} of the recording)")
a = np.array([x[:-1] for x in agg], float); hid = np.array([x[-1] == "hidden" for x in agg])
print(f"ALL nine: rates {a[:, 0].min():.2f}-{a[:, 1].max():.2f} Hz, min interval {a[:, 2].min():.2f} ms, <5 ms {a[:, 3].min():.3f}-{a[:, 3].max():.3f}, "
      f"<10 ms {a[:, 4].min():.3f}-{a[:, 4].max():.3f}, refractory losses {a[:, 5].min():.3f}-{a[:, 5].max():.3f}, cascade mean "
      f"{a[:, 6].min():.2f}-{a[:, 6].max():.2f} spikes, max {a[:, 7].max():.0f}; hidden silent share {a[hid, 9].min():.3f}-{a[hid, 10].max():.3f} "
      f"({a[hid, 11].min():.0f}-{a[hid, 12].max():.0f} spikes per neuron)")
hc = [v for (k, n), v in counts.items() if k == "hidden"]; dc = [v for (k, n), v in counts.items() if k == "dev"]
print(f"hidden spikes {min(hc)}-{max(hc)}; dev {min(dc)}-{max(dc)}; max hidden / max dev = {max(hc) / max(dc):.3f}")
for k, v in list(gt.items()) + list(dv.items()):
    print(f"{k}: rho={v['spectral_radius']:.3f} rho_eff={v['effective_spectral_radius']:.3f} mean eff={np.round(v['mean_efficacy_at_spikes'], 3).tolist()} "
          f"min eff={v['min_efficacy']:.3f} f={np.round(v['evoked_fraction'], 3).tolist()}")

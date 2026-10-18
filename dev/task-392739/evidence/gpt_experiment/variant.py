"""Hardening experiment for #392739 (run inside the verifier image, no network).

1. gen  : re-simulate the six hidden parameter sets with a modified level process (shorter, sharper
          regimes; larger variance) into /out/<variant>/hidden_i/ + ground_truth.json.
2. score: run the reference (/x/oracle_392739.py) and GPT's 392739 program with a fixed smoothing
          width (prior, smooth in 120-s bins) on those sets and print the errors (A, rho, f).

usage: python3 /x/variant.py gen <variant> <dwell_scale> <dwell_min> <lev_sd> [c_scale] [m_scale] [rep]
       python3 /x/variant.py score <variant> oracle|gpt:<smooth>:<prior>
"""
import importlib.util, json, shutil, sys, tempfile, time
from pathlib import Path
import numpy as np

sys.path.insert(0, "/x")


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = load("/tests/generate_data.py", "gen")
mode, variant = sys.argv[1], sys.argv[2]
root = Path("/out") / variant

if mode == "gen":
    scale, dmin, lev = float(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
    cscale = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0
    mscale = float(sys.argv[7]) if len(sys.argv) > 7 else 1.0
    rep = int(sys.argv[8]) if len(sys.argv) > 8 else 0
    truth = {}
    for name, spec in G.SPECS.items():
        if not name.startswith("hidden/"):
            continue
        sp = dict(spec)
        sp["dwell"] = max(dmin, spec["dwell"] * scale)
        sp["lev_sd"] = lev
        sp["c"] = [x * cscale for x in spec["c"]]
        sp["m"] = [x * mscale for x in spec["m"]]
        sim = G.simulate(sp, np.random.default_rng(spec["seed"] + 7919 * rep))
        ds = name.split("/")[1].replace("dataset_", "hidden_")
        G.write_dataset(root / ds, sim)
        A = np.asarray(sp["A"])
        truth[ds] = {"branching_matrix": A.tolist(), "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(A)))),
                     "endogenous_fraction": [float(sim["trig"][sim["types"] == i].mean()) for i in range(3)],
                     "dwell": sp["dwell"], "lev_sd": lev, "corr60": float(np.exp(-60 / sp["dwell"])),
                     "cv": float(np.sqrt(np.exp(lev ** 2) - 1)), "n": int(len(sim["times"])), "c": sp["c"]}
        print(ds, "dwell", round(sp["dwell"]), "corr60", round(truth[ds]["corr60"], 3), "cv", round(truth[ds]["cv"], 3), "n", truth[ds]["n"], "c", sp["c"], flush=True)
    (root / "ground_truth.json").write_text(json.dumps(truth, indent=1))
    sys.exit(0)

def simulate2f(spec, rng, sd_s, dwell_s):
    """As G.simulate, but the background level of channel i is L_c(t) * L_i(t): a common Markov-jump
    factor (spec lev_sd, dwell) times a channel-specific one (sd_s, dwell_s), independent."""
    A = np.asarray(spec["A"], float)
    m = np.asarray(spec["m"], float); depth = spec["depth"]; skew = spec["skew"]
    common = G.level_paths(rng, spec["lev_sd"], spec["dwell"])
    spec_paths = {i: G.level_paths(rng, sd_s, dwell_s) for i in range(G.D)}
    times, types, trig = [], [], []
    for d in range(G.N_DAYS):
        t0 = d * G.DAY + G.OPEN
        tc_, lc = common[d]
        for i in range(G.D):
            ts_, ls = spec_paths[i][d]
            grid = np.linspace(0, G.SESSION, 2001)
            lam_max = lc.max() * ls.max() * m[i] * G.shape(grid, depth[i], skew[i]).max() * 1.0001
            n = rng.poisson(lam_max * G.SESSION)
            tau = rng.uniform(0, G.SESSION, n)
            rc = np.searchsorted(tc_, tau, side="right") - 1
            rs = np.searchsorted(ts_, tau, side="right") - 1
            keep = rng.uniform(0, 1, n) < lc[rc] * ls[rs] * m[i] * G.shape(tau, depth[i], skew[i]) / lam_max
            for x in np.sort(tau[keep]):
                times.append(t0 + x); types.append(i); trig.append(False)
    frontier = list(range(len(times)))
    while frontier:
        nxt = []
        for k in frontier:
            j, tk = types[k], times[k]
            close = np.floor(tk / G.DAY) * G.DAY + G.OPEN + G.SESSION
            for i in range(G.D):
                nc = rng.poisson(A[i, j])
                if nc:
                    for dl in G.lomax_delays(rng, spec["c"][j], spec["g"][j], nc):
                        tcc = tk + dl
                        if tcc < close:
                            times.append(tcc); types.append(i); trig.append(True); nxt.append(len(times) - 1)
        frontier = nxt
    times = np.round(np.asarray(times), 3); types = np.asarray(types); trig = np.asarray(trig)
    order = np.lexsort((types, times))
    times, types, trig = times[order], types[order], trig[order]
    outages = G.make_outages(rng, spec["outage_frac"])
    rec = np.ones(len(times), bool)
    for a, b in outages:
        rec &= ~((times >= a) & (times < b))
    return dict(times=times[rec], types=types[rec], trig=trig[rec], outages=outages, n_regimes=0,
                n_total=int(len(times)), n_unrecorded=int((~rec).sum()))


if mode == "gen2f":
    # gen2f <variant> <lev_sd_common> <dwell_common_scale> <lev_sd_specific> <dwell_specific> <c_scale> <rep>
    sdc, dsc, sds, dws, cscale, rep = (float(x) for x in sys.argv[3:9])
    truth = {}
    for name, spec in G.SPECS.items():
        if not name.startswith("hidden/"):
            continue
        sp = dict(spec); sp["lev_sd"] = sdc; sp["dwell"] = max(280.0, spec["dwell"] * dsc)
        sp["c"] = [x * cscale for x in spec["c"]]
        sim = simulate2f(sp, np.random.default_rng(spec["seed"] + 7919 * int(rep)), sds, dws)
        ds = name.split("/")[1].replace("dataset_", "hidden_")
        G.write_dataset(root / ds, sim)
        A = np.asarray(sp["A"])
        truth[ds] = {"branching_matrix": A.tolist(), "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(A)))),
                     "endogenous_fraction": [float(sim["trig"][sim["types"] == i].mean()) for i in range(3)],
                     "n": int(len(sim["times"]))}
        print(ds, "n", truth[ds]["n"], flush=True)
    (root / "ground_truth.json").write_text(json.dumps(truth, indent=1))
    sys.exit(0)

truth = json.loads((root / "ground_truth.json").read_text())
method = sys.argv[3]
if method == "oracle":
    O = load("/x/oracle_392739.py", "oracle")
    run = lambda d: O.estimate(d)
elif method == "twofactor":
    TF = importlib.import_module("twofactor_core")      # imports base_core from /x
    run = lambda d: TF.estimate(d)
else:
    kind, smooth, prior = method.split(":")
    core = {"gptslow": "gpt_core_slow.py", "gptc3": "gpt_core_c3.py", "gptc4": "gpt_core_c4.py", "perch": "gpt_core_perch.py"}.get(kind, "gpt_core_392739.py")
    gpt = load(f"/x/{core}", "gptcore")
    gpt.demand_diagnostic = lambda *a, **k: (float(prior), float(smooth), (0.0, 0.0))
    run = lambda d: gpt.run(d)[0]
fails = 0
for ds in sorted(truth):
    t0 = time.time()
    ans = run(str(root / ds))
    A = np.asarray(ans["branching_matrix"]); f = np.asarray(ans["endogenous_fraction"]); tr = truth[ds]
    dA = np.abs(A - np.asarray(tr["branching_matrix"])).max()
    drho = float(np.max(np.abs(np.linalg.eigvals(A)))) - tr["spectral_radius"]
    df = np.abs(f - np.asarray(tr["endogenous_fraction"])).max()
    ok = dA <= 0.10 and abs(drho) <= 0.07 and df <= 0.10
    fails += not ok
    print(f"{variant} {method:12s} {ds}: maxdA {dA:.3f} drho {drho:+.3f} maxdf {df:.3f} {'PASS' if ok else 'FAIL'} [{time.time() - t0:.0f}s]", flush=True)
print(f"{variant} {method:12s} => {'REWARD 1' if fails == 0 else f'REWARD 0 ({fails} sets fail)'}", flush=True)

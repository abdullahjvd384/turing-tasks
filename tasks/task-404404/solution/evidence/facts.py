"""Every stated range of instruction.md (signed-flow-reflexivity, #404404) checked against the generator
specifications (tests/generate_data.py SPECS) and the shipped files (development and hidden), plus the recorded
signed-flow autocorrelation per file (diagnostic for the physical-premise table).

usage: python facts.py [--simulate] > facts.txt (from any directory)
  --simulate  when the shipped files are not there yet, regenerate every dataset in memory from SPECS with its
              shipped seed (the same arrays generate_data.py writes) and check those instead
"""
import inspect
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

TASK = Path(__file__).resolve().parents[2]
DEV_TRUTH = TASK.parents[1] / "dev" / "task-404404" / "dev_truth.json"
sys.path.insert(0, str(TASK / "tests"))
import generate_data as G  # noqa: E402

SIMULATE = "--simulate" in sys.argv[1:]
ok_all = True
skipped = []


def check(label, ok, detail):
    global ok_all
    ok_all &= bool(ok)
    print(f"[{'OK' if ok else 'FAIL'}] {label}: {detail}")


def skip(label, why):
    skipped.append(label)
    print(f"[SKIP] {label}: {why}")


def shape_ratio(amp, peak, window_steps):
    """Largest max/min of the daily shape over any window of window_steps 6-s steps."""
    h = np.arange(0, 48 * 600 + 1) / 600.0
    v = 1.0 + amp * np.cos(2.0 * np.pi * (h - peak) / 24.0)
    return max(v[k:k + window_steps + 1].max() / v[k:k + window_steps + 1].min() for k in range(0, 24 * 600))


def corr_margin(lev):
    """min over u >= 30 s of corr(L(t), L(t+u)) - (1 - u/1200), and the corr at u = 30 s."""
    sd, tau, form = lev["sd"], lev["tau"], lev["form"]
    u = np.r_[np.arange(30.0, 3000.0, 1.0), np.arange(3000.0, 20000.0, 50.0)]
    if form == "jump":                     # fresh independent values at Poisson changes: corr = P(no change in u)
        c = np.exp(-u / tau)
    elif form == "semimarkov":             # stationary renewal, gamma(3) regimes of mean tau: P(no renewal in u)
        x = np.linspace(0.0, 40.0 * tau, 400001)
        sf = stats.gamma(3.0, scale=tau / 3.0).sf(x)
        tail = np.cumsum(sf[::-1])[::-1] * (x[1] - x[0])
        c = np.interp(u, x, tail) / tau
    else:                                  # log-OU constant on a 10-s grid: grid lag at most u + 10 s
        lag = u + 10.0
        c = (np.exp(sd * sd * np.exp(-lag / tau)) - 1.0) / (np.exp(sd * sd) - 1.0)
    return float((c - (1.0 - u / 1200.0)).min()), float(c[0])


def diag_margin(S, O):
    """min over i of S[i][i] minus the largest other entry of row i and column i of S and of O."""
    out = []
    for i in range(G.NI):
        others = [S[i, k] for k in range(G.NI) if k != i] + [S[k, i] for k in range(G.NI) if k != i]
        others += list(O[i, :]) + list(O[:, i])
        out.append(S[i, i] - max(others))
    return float(min(out))


def sign_acf(t, inst, buy, lags_bins, width=60.0):
    """Autocorrelation of the net buy-minus-sell trade count in `width`-s bins over the record, pooled and per
    instrument, at the given lags (in bins)."""
    nb = int(G.RECORD_S // width)
    b = np.minimum((t // width).astype(int), nb - 1)
    sg = np.where(buy, 1.0, -1.0)

    def acf(x):
        x = x - x.mean()
        v = (x * x).sum()
        return [float((x[:-L] * x[L:]).sum() / v) for L in lags_bins]
    pooled = acf(np.bincount(b, weights=sg, minlength=nb))
    per = [acf(np.bincount(b[inst == i], weights=sg[inst == i], minlength=nb)) for i in range(G.NI)]
    return pooled, per, nb


print("== generator constants and structure (tests/generate_data.py)")
src_sim = inspect.getsource(G.simulate)
check("three instruments, 30-day record, 600-s delay support", (G.NI, G.RECORD_S, G.DELAY_MAX) == (3, 2592000.0, 600.0),
      f"NI {G.NI}, RECORD_S {G.RECORD_S}, DELAY_MAX {G.DELAY_MAX}")
check("follow-on window 0.01-2 s on the true clock", (G.FOLLOW_LO, G.FOLLOW_HI) == (0.01, 2.0)
      and "window_draw(rng, law[\"delay\"], law, FOLLOW_LO, FOLLOW_HI, n)" in src_sim,
      f"FOLLOW_LO {G.FOLLOW_LO}, FOLLOW_HI {G.FOLLOW_HI}; times rounded to 1 ms after simulation "
      "(np.round(..., 3)), so a recorded delay can be up to 1 ms outside")
check("exogenous decisions buy or sell with probability 1/2", "1 if rng.uniform() < 0.5 else -1" in src_sim,
      "execute(t0, i, 0, 1 if rng.uniform() < 0.5 else -1)")
check("levels: one activity_level draw per instrument from the same law", "activity_level(rng, spec[\"level\"])" in src_sim
      and "for i in range(NI):" in src_sim, "starts, vals = activity_level(rng, spec['level']) inside the instrument loop")
check("every trade (primary or follow-on) can evoke decisions", "nxt.extend(range(first, len(tt)))" in src_sim,
      "the next generation holds every trade of each evoked decision; the first generation every exogenous trade")
check("Lomax delay densities truncated to [0, 600] s", "DELAY_MAX" in inspect.getsource(G.lomax_delay), "lomax_delay")
src_err = inspect.getsource(G.classification_errors)
check("errors linked w.p. kap between consecutive same-instrument trades of one 2-s snapshot frame (same side: same status; "
      "opposite sides: never both wrong), else fresh w.p. eps_i", G.POLL_S == 2.0 and "frame[p] == frame[k]" in src_err
      and "u_link[k] < kap" in src_err and "e_i / (1.0 - e_i)" in src_err, "classification_errors")
check("the recorded side flips the true side (mislabelled buy and sell equally likely)",
      "np.where(flip, -side, side)" in src_sim, "obs = np.where(flip, -side, side); exogenous sides symmetric")

print("== per specification")
print("spec              | shape max/min 1 h | level CV | corr margin (u>=30 s) | follow-on var | stay | "
      "cS / gS | cO / gO | S diag margin | eps / kap | R_imb, R")
cv_max, shp_max, var_max, Ris, Rs = 0.0, 0.0, 0.0, [], []
for name, s in G.SPECS.items():
    shp = max(shape_ratio(a, p, 600) for a, p in zip(s["amp"], s["peak"]))
    sd = s["level"]["sd"]
    cv = float(np.sqrt(np.exp(sd * sd) - 1.0))
    marg, c30 = corr_margin(s["level"])
    var = G.followon_var(s["burst"])
    K, Kimb = G.signed_matrices(s)
    R, Ri = G.radius(K), G.radius(Kimb)
    S, O = np.asarray(s["S"], float), np.asarray(s["O"], float)
    dm = diag_margin(S, O)
    mix = np.asarray(s["burst"]["mix"])
    stay = np.diag(mix)
    off = mix[~np.eye(3, dtype=bool)].reshape(3, 2)
    Rs.append(R); Ris.append(Ri); cv_max = max(cv_max, cv); shp_max = max(shp_max, shp); var_max = max(var_max, var)
    print(f"{name:17s} | {shp:.3f} | {cv:.3f} | {marg:+.4f} ({s['level']['form']}, corr(30 s) {c30:.4f}) | {var:.2f} | "
          f"{stay[0]:.2f} | {min(s['cS'])}-{max(s['cS'])} / {min(s['gS'])}-{max(s['gS'])} | "
          f"{min(s['cO'])}-{max(s['cO'])} / {min(s['gO'])}-{max(s['gO'])} | {dm:+.3f} | {s['eps']} / {s['kap']} | "
          f"{Ri:.3f}, {R:.3f}")
    check(f"{name}: corr >= 1 - u/1200 for every u >= 30 s", marg >= 0, f"margin {marg:+.4f}")
    check(f"{name}: follow-on stays on the primary instrument w.p. in [0.3, 0.7], one value for every primary "
          f"instrument, other two equally likely",
          np.allclose(stay, stay[0]) and 0.3 <= stay[0] <= 0.7 and np.allclose(off[:, 0], off[:, 1])
          and np.allclose(mix.sum(1), 1.0), f"stay {stay.tolist()}")
    check(f"{name}: 2 <= c <= 20, 0.4 <= gamma <= 0.9 (same-side and opposite-side kernels)",
          all(min(s[k]) >= 2 and max(s[k]) <= 20 for k in ("cS", "cO"))
          and all(min(s[k]) >= 0.4 and max(s[k]) <= 0.9 for k in ("gS", "gO")),
          f"cS {s['cS']} gS {s['gS']} cO {s['cO']} gO {s['gO']}")
    check(f"{name}: each S[i][i] exceeds every other entry of row i and column i of S and O", dm > 0,
          f"smallest margin {dm:+.3f}")
    check(f"{name}: 0.05 <= eps_i <= 0.23 and 0.4 <= kap <= 0.92",
          min(s["eps"]) >= 0.05 and max(s["eps"]) <= 0.23 and 0.4 <= s["kap"] <= 0.92,
          f"eps {s['eps']} kap {s['kap']}")
    check(f"{name}: S, O non-negative", (S >= 0).all() and (O >= 0).all(), "")
    check(f"{name}: one follow-on count law for every primary instrument (scalar p and law)",
          np.isscalar(s["burst"]["p"]) and isinstance(s["burst"]["law"], str), f"p {s['burst']['p']} {s['burst']['law']}")
check("daily shape: largest / smallest within any one hour <= 1.8", shp_max <= 1.8, f"max {shp_max:.3f}")
check("level: log-normal at every time in every dataset (all forms: exp of a Gaussian)", True,
      "jump / semimarkov: log-normal values; logou: exp of a stationary Gaussian AR(1) on a 10-s grid")
check("level: standard deviation <= 0.9 x mean", cv_max <= 0.9, f"max CV {cv_max:.3f}")
check("follow-on count variance (0 for a decision that is not a burst) <= 10", var_max <= 10, f"max {var_max:.2f}")
check("R = rho((S + O)(I + C)) < 1 in every dataset (subcritical)", max(Rs) < 1, f"{min(Rs):.3f}-{max(Rs):.3f}")
print(f"imbalance reflexivity R_imb (truth) {min(Ris):.3f}-{max(Ris):.3f}; ratio R_imb / R "
      f"{min(a / b for a, b in zip(Ris, Rs)):.3f}-{max(a / b for a, b in zip(Ris, Rs)):.3f}")
exp_tr = {n: float(G.expected_counts(s)[1].sum()) for n, s in G.SPECS.items()}
def lomax_stats(c, g):
    """Median delay (s) and mass within 1 s / after 100 s of the truncated Lomax density on [0, 600] s."""
    z = 1.0 - (1.0 + 600.0 / c) ** (-g)
    cdf = lambda s_: (1.0 - (1.0 + s_ / c) ** (-g)) / z
    med = c * ((1.0 - 0.5 * z) ** (-1.0 / g) - 1.0)
    return med, cdf(1.0), 1.0 - cdf(100.0)


st = [(lomax_stats(c, g), side) for s_ in G.SPECS.values()
      for side, cs, gs in (("same", s_["cS"], s_["gS"]), ("opposite", s_["cO"], s_["gO"])) for c, g in zip(cs, gs)]
for side in ("same", "opposite"):
    v = [x for x, sd in st if sd == side]
    print(f"{side}-side delay densities (all specs): median {min(a for a, _, _ in v):.1f}-{max(a for a, _, _ in v):.1f} s; "
          f"within 1 s {100 * min(b for _, b, _ in v):.1f}-{100 * max(b for _, b, _ in v):.1f} %; "
          f"after 100 s {100 * min(c for _, _, c in v):.1f}-{100 * max(c for _, _, c in v):.1f} %")
check("for every j, gamma of the opposite-side density exceeds that of the same-side density (stated)",
      all(go > gs for s_ in G.SPECS.values() for go, gs in zip(s_["gO"], s_["gS"])), "gO > gS in every spec")
check("each O[i][i] exceeds every other entry of row i and column i of O (stated)",
      all(all(np.asarray(s_["O"])[i, i] > max(np.delete(np.asarray(s_["O"])[i], i).max(),
                                               np.delete(np.asarray(s_["O"])[:, i], i).max()) for i in range(3))
          for s_ in G.SPECS.values()), "O diagonal dominance")
print("expected trades per dataset (stationary approximation): "
      + ", ".join(f"{n.split('/')[0][0]}{n[-1]} {v:.0f}" for n, v in exp_tr.items()))

print("== shipped files")
gt_path = TASK / "tests" / "data" / "ground_truth.json"
files = {f"dev/dataset_{k}": (TASK / "environment" / "data" / f"dataset_{k}" / "trades.csv",
                              TASK / "environment" / "data" / f"dataset_{k}" / "record.csv") for k in (1, 2, 3)}
files.update({f"hidden/dataset_{k}": (TASK / "tests" / "data" / f"hidden_{k}" / "hidden_trades.csv",
                                      TASK / "tests" / "data" / f"hidden_{k}" / "hidden_record.csv") for k in range(1, 7)})
have_files = all(a.exists() and b.exists() for a, b in files.values()) and gt_path.exists()
data, truth = {}, {}
if have_files:
    gt = json.loads(gt_path.read_text())
    dt = json.loads(DEV_TRUTH.read_text()) if DEV_TRUTH.exists() else {}
    recs = set()
    for name, (tp, rp) in files.items():
        tr = pd.read_csv(tp, dtype={"side": str})
        rc = pd.read_csv(rp)
        recs.add((tuple(rc.columns), tuple(rc.iloc[0])))
        check(f"{name}: columns time, instrument, side", list(tr.columns) == ["time", "instrument", "side"], list(tr.columns))
        data[name] = (tr["time"].to_numpy(float), tr["instrument"].to_numpy(), tr["side"].to_numpy(object))
        kind, ds = name.split("/")
        key = ds if kind == "dev" else ds.replace("dataset_", "hidden_")
        src_t = dt if kind == "dev" else gt
        if key in src_t:
            truth[name] = src_t[key]
    check("record.csv: start 0, end 2592000 in every shipped dataset",
          recs == {(("start", "end"), (0.0, 2592000.0))}, sorted(recs))
    if not DEV_TRUTH.exists():
        skip("development truth (misclassified shares, n_trades)", f"{DEV_TRUTH} not written yet")
elif SIMULATE:
    print(f"shipped files missing: regenerating every dataset in memory from SPECS with its shipped seed (--simulate)")
    for name, s in G.SPECS.items():
        t, inst, obs, endo, side, flip = G.simulate(s, np.random.default_rng(s["seed"]))
        data[name] = (t, inst, np.where(obs > 0, "buy", "sell").astype(object))
        truth[name] = G.truth_record(s, t, inst, obs, endo, side, flip)
    check("record.csv: start 0, end 2592000 (write_record writes 0.000, RECORD_S)", G.RECORD_S == 2592000.0, "")
else:
    skip("shipped files", "not generated yet (tests/data, environment/data); rerun after generation or with --simulate")

if data:
    for name, (t, inst, side) in data.items():
        check(f"{name}: times sorted, in [0, 2592000), millisecond resolution; labels 0-2; sides only buy / sell",
              bool(np.all(np.diff(t) >= 0)) and t.min() >= 0 and t.max() < G.RECORD_S
              and bool(np.allclose(np.round(t * 1000), t * 1000, rtol=0, atol=1e-6))
              and set(np.unique(inst).tolist()) <= {0, 1, 2} and set(np.unique(side).tolist()) <= {"buy", "sell"},
              f"{len(t)} trades, {t.min():.3f}-{t.max():.3f} s")
        if name in truth:
            tr = truth[name]
            check(f"{name}: trade count equals the truth's n_trades", tr["n_trades"] == len(t), tr["n_trades"])
            ms = tr["misclassified_share"]
            check(f"{name}: realised misclassified share per instrument in [0.05, 0.23]",
                  min(ms) >= 0.05 and max(ms) <= 0.23, f"{np.round(ms, 4).tolist()} (eps {tr['misclassification']})")
    hid = [len(data[f"hidden/dataset_{k}"][0]) for k in range(1, 7)]
    dev = [len(data[f"dev/dataset_{k}"][0]) for k in (1, 2, 3)]
    ratio = max(hid) / max(dev)
    print(f"hidden trade counts {hid}: {min(hid)}-{max(hid)}; development {dev}; "
          f"max hidden / max development = {ratio:.4f}")
    nlo, nhi = int(np.floor(min(hid) / 1000) * 1000), int(np.ceil(max(hid) / 1000) * 1000)
    rat = np.ceil(ratio * 100 - 1e-9) / 100
    print(f"suggested instruction values: <NLO> {nlo:,}  <NHI> {nhi:,}  <RATIO> {rat:.2f}")
    instr = (TASK / "instruction.md").read_text(encoding="utf-8")
    m = re.search(r"between ([\d,]+) and ([\d,]+) trades, at most ([\d.]+) times", instr)
    m2 = re.search(r"between ([\d,]+) and ([\d,]+) trades, no more than the largest development dataset", instr)
    if m or m2:
        mm = m or m2
        lo, hi = int(mm.group(1).replace(",", "")), int(mm.group(2).replace(",", ""))
        r = float(m.group(3)) if m else 1.0
        check("instruction: hidden trade counts within the stated range and ratio",
              lo <= min(hid) and max(hid) <= hi and ratio <= r, f"stated {lo}-{hi}, {r}")
    else:
        skip("instruction: hidden trade count range", "placeholders <NLO> <NHI> <RATIO> not filled yet")
    if truth:
        fs = [v for tr in truth.values() for v in tr["endogenous_fraction"]]
        print(f"truth: endogenous fraction {min(fs):.3f}-{max(fs):.3f}; "
              f"trades per instrument {min(n for tr in truth.values() for n in tr['n_by_instrument'])}-"
              f"{max(n for tr in truth.values() for n in tr['n_by_instrument'])}")

    print("== recorded signed flow: autocorrelation of the net buy-minus-sell trade count in 60-s bins "
          "(diagnostic, physical-premise review)")
    lags = (1, 10, 60)
    print("file              | pooled lag 1 min / 10 min / 1 h | per instrument (10 min, 1 h)")
    acfs = []
    for name, (t, inst, side) in data.items():
        pooled, per, nb = sign_acf(t, inst, side == "buy", lags)
        acfs.append(pooled)
        print(f"{name:17s} | {pooled[0]:+.4f} / {pooled[1]:+.4f} / {pooled[2]:+.4f} | "
              + "  ".join(f"{p[1]:+.4f}, {p[2]:+.4f}" for p in per))
    print(f"(sampling sd of one lag under independence about 1/sqrt({nb}) = {1 / np.sqrt(nb):.4f}); range lag 10 min "
          f"{min(a[1] for a in acfs):+.4f}..{max(a[1] for a in acfs):+.4f}, lag 1 h "
          f"{min(a[2] for a in acfs):+.4f}..{max(a[2] for a in acfs):+.4f}")

instr = (TASK / "instruction.md").read_text(encoding="utf-8")
m = re.search(r"must not exceed ([\d.]+) for each entry of `same_side_response`, ([\d.]+) for each entry of "
              r"`opposite_side_response`, ([\d.]+) for `imbalance_reflexivity`(?:,| and) ([\d.]+) for each "
              r"endogenous fraction(?:,? and ([\d.]+) for each misclassified fraction)?", " ".join(instr.split()))
if m:
    src = (TASK / "tests" / "test_state.py").read_text()
    names = ("TOL_S", "TOL_O", "TOL_RI", "TOL_F", "TOL_E")
    tol = {}
    for k in names:
        mt = re.search(rf"^{k} = ([0-9.]+)", src, re.M)
        tol[k] = float(mt.group(1)) if mt else None
    stated = dict(zip(names, (None if x is None else float(x) for x in m.groups())))
    check("instruction tolerances equal TOL_S, TOL_O, TOL_RI, TOL_F, TOL_E of tests/test_state.py "
          "(the fifth bound: misclassified fraction)",
          all(stated[k] is not None and stated[k] == tol[k] for k in names), f"instruction {stated}, tests {tol}")
else:
    skip("instruction tolerances", "tolerance sentence not found (placeholders not filled yet?)")

print(("ALL OK" if ok_all else "SOME CHECKS FAILED") + (f" ({len(skipped)} skipped: {'; '.join(skipped)})" if skipped else ""))

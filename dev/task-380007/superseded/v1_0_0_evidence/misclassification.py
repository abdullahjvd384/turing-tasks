"""Misclassification re-simulation (Physical premise fix of 2026-11-14): the generator assumes that a reacting
trader recognises perfectly whether a trade belongs to an exogenous (informed) decision or to an evoked one (clip
size on the public feed). Here each trade's cause is MISPERCEIVED with probability ERR independently: the weight
w its offspring use is then the one of the other class (kappa instead of 1, or 1 instead of kappa).
Writes a development-style folder (trades.csv, record.csv, truth.json with the GENERATING parameters); the
reference (solution/estimate.py, via dev/task-380007/runfit.py) is then fitted to it.
Misperception independent of everything else gives, in mean, the stated model with
  kappa_eff = ((1 - e) kappa + e) / ((1 - e) + e kappa)   and   A_eff = ((1 - e) + e kappa) A_X
(an exogenous trade evokes (1 - e) + e kappa times B_X on average, an endogenous one (1 - e) kappa + e times B_X);
--score compares the fits with both the generating and the effective values.
usage: misclassification.py SPEC_NAME ERR OUT_DIR [SEED_OFFSET]
       misclassification.py --score ROOT > misclassification.txt   (ROOT/<tag>/truth.json, ROOT/out/ref_<tag>.json)"""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
import generate_data as G  # noqa: E402


def simulate_err(spec, rng, err):
    BX = np.asarray(spec["BX"], float)
    kap = float(spec["kappa"])
    bl = spec["burst"]
    tt, ii, cc = [], [], []

    def execute(t0, i, endo):
        new = []
        if t0 < G.T_END:
            tt.append(t0); ii.append(i); cc.append(2 if endo else 0); new.append(len(tt) - 1)
        if rng.uniform() < bl["p"]:
            n = G.size_draw(rng, bl)
            for k, d in zip(rng.choice(G.D, n, p=bl["mix"][i]), G.delay_draw(rng, bl, n)):
                if t0 + d < G.T_END:
                    tt.append(t0 + d); ii.append(int(k)); cc.append(3 if endo else 1); new.append(len(tt) - 1)
        return new

    common = G.factor_path(rng, spec["C"], G.T_END)
    wave = []
    for i in range(G.D):
        own = G.factor_path(rng, spec["Dq"], G.T_END)
        top = common[1].max() * own[1].max() * spec["m"][i] * (1.0 + spec["a"][i]) * 1.0001
        x = np.sort(rng.uniform(0.0, G.T_END, rng.poisson(top * G.T_END)))
        lam = (G.lookup(common, x) * G.lookup(own, x) * spec["m"][i]
               * G.daily((x % G.DAY) / 3600.0, spec["a"][i], spec["h"][i]))
        for t0 in x[rng.uniform(0.0, 1.0, len(x)) < lam / top]:
            wave.extend(execute(t0, i, False))
    flips = 0; total = 0
    while wave:
        nxt = []
        for k in wave:
            j, tk = ii[k], tt[k]
            evoked = cc[k] >= 2
            total += 1
            if rng.uniform() < err:
                evoked = not evoked; flips += 1
            w = kap if evoked else 1.0
            for i in range(G.D):
                nc = rng.poisson(w * BX[i, j])
                if nc == 0:
                    continue
                for d in G.lomax_draw(rng, spec["c"][j], spec["g"][j], nc):
                    if tk + d < G.T_END:
                        nxt.extend(execute(tk + d, i, True))
        wave = nxt
    t = np.round(np.asarray(tt), 3); ins = np.asarray(ii, np.int64); cause = np.asarray(cc, np.int64)
    o = np.lexsort((ins, t))
    return t[o], ins[o], cause[o], flips / max(total, 1)


def score(root):
    print(__doc__.split("usage")[0].strip())
    print()
    print("spec / e: realised flip share | kappa: generating, effective, estimated | estimate - generating, "
          "estimate - effective | rho(A_N) error vs generating / effective | max |dA| vs generating / effective")
    for t_path in sorted(root.glob("*/truth.json")):
        tag = t_path.parent.name
        f = root / "out" / f"ref_{tag}.json"
        if not f.exists():
            continue
        t = json.loads(t_path.read_text()); r = json.loads(f.read_text())
        e, k = t["misperception"], t["damping"]
        keff = ((1 - e) * k + e) / ((1 - e) + e * k)
        AX = np.asarray(t["response_matrix"], float); Aeff = ((1 - e) + e * k) * AX
        A = np.asarray(r["response_matrix"], float); kh = float(r["damping"])
        rh = float(np.max(np.abs(np.linalg.eigvals(kh * A))))
        rg = float(np.max(np.abs(np.linalg.eigvals(k * AX)))); re_ = float(np.max(np.abs(np.linalg.eigvals(keff * Aeff))))
        print(f"{tag:8s} e {e:.1f}: {t['realised_flip_rate']:.3f} | {k:.2f} {keff:.3f} {kh:.3f} | {kh - k:+.3f} "
              f"{kh - keff:+.3f} | {rh - rg:+.3f} / {rh - re_:+.3f} | {np.abs(A - AX).max():.3f} / "
              f"{np.abs(A - Aeff).max():.3f}")


if __name__ == "__main__":
    if sys.argv[1] == "--score":
        score(Path(sys.argv[2]))
        sys.exit(0)
    name, err, out = sys.argv[1], float(sys.argv[2]), Path(sys.argv[3]).resolve()
    off = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    spec = G.SPECS[name]
    t, ins, cause, rate = simulate_err(spec, np.random.default_rng(spec["seed"] + 1000 * off), err)
    G.write_dataset(out, t, ins)
    rec = G.truth_record(spec, t, ins, cause)
    rec.update(seed_offset=off, misperception=err, realised_flip_rate=rate)
    (out / "truth.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(name, err, rec["n_trades"], round(rate, 4))

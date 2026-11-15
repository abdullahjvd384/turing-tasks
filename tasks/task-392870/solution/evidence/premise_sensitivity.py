"""Premise sensitivity (task 392870, news-spike-reflexivity): how far the reference moves when the data depart from
the stated idealisations in ways a real market might. Each variant re-simulates a hidden specification with ONE
departure (everything else as tests/generate_data.py, the same seed scheme with offset 7), fits the reference
(solution/estimate.py, unchanged) and reports its errors against the truth of the variant data:

  latency     every news-driven decision waits a further U(2, 10) s (a reading / decision latency: the profile
              starts after a delay instead of at the news time)
  machine     15 % of the news-driven decisions are sub-second machine reactions (delay U(0.05, 1) s), above the
              stated profile cap
  diurnal     the news rate follows the daily cycle: events thinned by (1 + a cos(2 pi (h - h0) / 24)) / (1 + a)
              with the specification's mean amplitude and peak hour (base rate rescaled to keep the event count)
  smoothboost the after-news reactivity decays smoothly instead of ending at 600 s: a trade evokes with
              1 + kappa exp(-(t - tau) / 600) after the latest news event at tau (same area as the stated window)
  newslevel   the common factor C is raised by the factor 1 + 0.5 E_k for 30 min after news event k (news moves
              market-wide attention too)

usage: python premise_sensitivity.py OUT_DIR SPEC VARIANT      (writes OUT_DIR/<spec>_<variant>/ data + truth)
       python premise_sensitivity.py --fit DATA_DIR OUT_JSON   (reference fit on one variant folder)
       python premise_sensitivity.py --summary DATA_ROOT FITS_DIR  (table; fits as ref_<spec>_<variant>.json with an
                                                                   "answer" field, or a bare answer)
Every variant keeps the stated after-news reactivity (1 + kappa within 600 s) except smoothboost, which replaces
its shape.
"""
import json
import os
import sys
sys.dont_write_bytecode = True
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "tests"))
import generate_data as G  # noqa: E402

D = G.D


def simulate_variant(spec, rng, variant):
    B0 = np.asarray(spec["B"], float)
    bl = spec["burst"]; nw = spec["news"]
    tt, ii, cc = [], [], []

    def execute(t0, i, code):
        new = []
        if t0 < G.T_END:
            tt.append(t0); ii.append(i); cc.append(code); new.append(len(tt) - 1)
        if rng.uniform() < bl["p"]:
            n = G.size_draw(rng, bl)
            for k, d in zip(rng.choice(D, n, p=bl["mix"][i]), G.delay_draw(rng, bl, n)):
                if t0 + d < G.T_END:
                    tt.append(t0 + d); ii.append(int(k)); cc.append(code + 1); new.append(len(tt) - 1)
        return new

    # news events first (the newslevel variant needs them for the factor)
    rate = nw["rate"]
    amp = float(np.mean(spec["a"])); h0 = float(np.mean(spec["h"]))
    if variant == "diurnal":
        ne = rng.poisson(rate * G.T_END * (1.0 + amp))
        tau = np.sort(rng.uniform(0.0, G.T_END, ne))
        keep = rng.uniform(size=ne) < G.daily((tau % G.DAY) / 3600.0, amp, h0) / (1.0 + amp)
        tau = tau[keep]
    else:
        tau = np.sort(rng.uniform(0.0, G.T_END, rng.poisson(rate * G.T_END)))
    ne = len(tau)
    size = G.news_size(rng, nw, ne)

    common = G.factor_path(rng, spec["C"], G.T_END)
    if variant == "newslevel":
        edges, vals = common
        grid = np.arange(0.0, G.T_END, 10.0)
        cv = G.lookup(common, grid)
        boost = np.ones_like(grid)
        for tk, ek in zip(tau, size):
            a_, b_ = np.searchsorted(grid, [tk, tk + 1800.0])
            boost[a_:b_] *= 1.0 + 0.5 * ek
        common = (grid, cv * boost)
    wave = []
    for i in range(D):
        own = G.factor_path(rng, spec["Dq"], G.T_END)
        top = common[1].max() * own[1].max() * spec["m"][i] * (1.0 + spec["a"][i]) * 1.0001
        x = np.sort(rng.uniform(0.0, G.T_END, rng.poisson(top * G.T_END)))
        lam = (G.lookup(common, x) * G.lookup(own, x) * spec["m"][i]
               * G.daily((x % G.DAY) / 3600.0, spec["a"][i], spec["h"][i]))
        for t0 in x[rng.uniform(0.0, 1.0, len(x)) < lam / top]:
            wave.extend(execute(t0, i, 0))
    for ke in range(ne):
        for i in range(D):
            n = rng.poisson(size[ke] * nw["load"][i])
            d = G.news_delay(rng, nw, n)
            if variant == "latency":
                d = d + rng.uniform(2.0, 10.0, n)
            elif variant == "machine":
                fast = rng.uniform(size=n) < 0.15
                d[fast] = rng.uniform(0.05, 1.0, int(fast.sum()))
            for dd in d:
                if tau[ke] + dd < G.T_END:
                    wave.extend(execute(tau[ke] + dd, i, 4))
    while wave:
        nxt = []
        for k in wave:
            j, tk = ii[k], tt[k]
            kap = float(spec["kappa"])
            p = np.searchsorted(tau, tk, side="right") - 1
            if variant == "smoothboost":
                mult = 1.0 + (kap * np.exp(-(tk - tau[p]) / 600.0) if p >= 0 else 0.0)
            else:
                mult = 1.0 + kap if (p >= 0 and tk - tau[p] <= G.NEWS_WINDOW) else 1.0
            for i in range(D):
                nc = rng.poisson(mult * B0[i, j])
                if nc == 0:
                    continue
                for d in G.lomax_draw(rng, spec["c"][j], spec["g"][j], nc):
                    if tk + d < G.T_END:
                        nxt.extend(execute(tk + d, i, 2))
        wave = nxt
    t = np.round(np.asarray(tt), 3); ins = np.asarray(ii, np.int64); cause = np.asarray(cc, np.int64)
    o = np.lexsort((ins, t))
    return t[o], ins[o], cause[o], ne


def make(out_dir, spec_name, variant):
    spec = G.SPECS[f"hidden/{spec_name.replace('hidden_', 'dataset_')}"]
    t, ins, cause, ne = simulate_variant(spec, np.random.default_rng(spec["seed"] + 7000), variant)
    out = Path(out_dir) / f"{spec_name}_{variant}"
    G.write_dataset(out, t, ins)
    rec = G.truth_record(spec, t, ins, cause, ne)
    rec["variant"] = variant
    # newsreact: the trade-level matrix of trades outside the 600-s after-news windows is A; inside it is 1.5 A
    with open(out / "truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1))
    return out


def summary(data_root, fits_dir):
    tol = {"A": 0.070, "rho": 0.095, "f": 0.070, "n": 0.090}
    print("variant     spec      A entry  rho(A)   endogenous  news    worst / bound")
    for v in ("latency", "machine", "diurnal", "newslevel", "smoothboost"):
        for sp in ("hidden_1", "hidden_3", "hidden_5"):
            d = Path(data_root) / f"{sp}_{v}"
            r = json.loads((Path(fits_dir) / f"ref_{sp}_{v}.json").read_text())
            a = r.get("answer", r)
            tr = json.loads((d / "truth.json").read_text())
            A = np.asarray(a["branching_matrix"]); At = np.asarray(tr["branching_matrix"])
            rho = float(np.max(np.abs(np.linalg.eigvals(A))))
            ef = float(np.abs(np.asarray(a["endogenous_fraction"]) - tr["endogenous_fraction"]).max())
            nf = float(np.abs(np.asarray(a["news_fraction"]) - tr["news_fraction"]).max())

            def row(lab, At_, rt):
                e = dict(A=float(np.abs(A - At_).max()), rho=rho - rt, f=ef, n=nf)
                w = max(e["A"] / tol["A"], abs(e["rho"]) / tol["rho"], e["f"] / tol["f"], e["n"] / tol["n"])
                print(f"{lab:11s} {sp}  {e['A']:.4f}   {e['rho']:+.4f}  {e['f']:.4f}      {e['n']:.4f}  {w:.2f}")
            row(v, At, tr["spectral_radius"])


if __name__ == "__main__":
    if sys.argv[1] == "--summary":
        summary(sys.argv[2], sys.argv[3])
    elif sys.argv[1] == "--fit":
        os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
        sys.path.insert(0, str(HERE.parent))
        import estimate as R
        est, _ = R.fit(sys.argv[2])
        with open(sys.argv[3], "w") as fh:
            json.dump(R.answer(est), fh, indent=1)
    else:
        print(make(sys.argv[1], sys.argv[2], sys.argv[3]))

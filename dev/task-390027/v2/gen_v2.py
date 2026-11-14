"""Bench generator for the v2 hardening of #390027: the v1 generator plus candidate structures.
  lag: dict per instrument {i: (kind, params, lo, hi)} -> instrument-specific trigger-lag laws (lo..hi within [0,5])
  trig: dict(form="episodes", on=mean on-length s, off=mean off-length s) -> triggers only in on-episodes (rate nu*(on+off)/on)
usage: gen_v2.py OUT BASE CAND SEED"""
import importlib.util, json, sys, copy
from pathlib import Path
import numpy as np
spec_ = importlib.util.spec_from_file_location("G", str(Path(__file__).resolve().parents[3] / "tasks/task-390027/tests/generate_data.py"))
G = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(G)

def lag_draw(rng, sh, i):
    L = sh.get("ilag")
    if L is None:
        return G.window_draw(rng, sh["lag"], sh, 0.0, G.SHOCK_W, 1)[0]
    kind, par, lo, hi = L[i]
    return G.window_draw(rng, kind, par, lo, hi, 1)[0]

def trigger_times(rng, sh):
    T0, T1 = -G.SHOCK_W, G.RECORD_S
    tr = sh.get("trig")
    if tr is None:
        return np.sort(rng.uniform(T0, T1, rng.poisson(sh["nu"] * (T1 - T0))))
    on, off = tr["on"], tr["off"]
    rate = sh["nu"] * (on + off) / on
    out = []; t = T0 - rng.uniform(0, on + off); state = rng.uniform() < on / (on + off)
    while t < T1:
        d = rng.exponential(on if state else off)
        if state:
            a, b = max(t, T0), min(t + d, T1)
            if b > a:
                out.append(rng.uniform(a, b, rng.poisson(rate * (b - a))))
        t += d; state = not state
    return np.sort(np.concatenate(out)) if out else np.zeros(0)

def simulate(spec, rng):
    B = np.asarray(spec["B"], float); law, sh = spec["burst"], spec["shock"]
    tt, ii, endo, kind = [], [], [], []
    def execute(t0, i, cause, k):
        tt.append(t0); ii.append(i); endo.append(cause); kind.append(k)
        if rng.uniform() < law["p"]:
            n = G.followon_count(rng, law); legs = rng.choice(G.NI, n, p=law["mix"][i])
            for leg, dl in zip(legs, G.window_draw(rng, law["delay"], law, G.FOLLOW_LO, G.FOLLOW_HI, n)):
                if t0 + dl < G.RECORD_S:
                    tt.append(t0 + dl); ii.append(int(leg)); endo.append(cause); kind.append(k)
    for i in range(G.NI):
        starts, vals = G.activity_level(rng, spec["level"])
        top = vals.max() * spec["m"][i] * (1.0 + spec["amp"][i]) * 1.0001
        cand = np.sort(rng.uniform(0.0, G.RECORD_S, rng.poisson(top * G.RECORD_S)))
        hour = (cand % G.DAY_S) / 3600.0
        lam = (vals[np.searchsorted(starts, cand, side="right") - 1] * spec["m"][i]
               * (1.0 + spec["amp"][i] * np.cos(2.0 * np.pi * (hour - spec["peak"][i]) / 24.0)))
        for t0 in cand[rng.uniform(0.0, 1.0, len(cand)) < lam / top]:
            execute(t0, i, 0, 0)
    nshock = 0
    for tau in trigger_times(rng, sh):
        S = G.SUBSETS[rng.choice(len(G.SUBSETS), p=sh["pi"])]; rec = 0
        if "seq" in sh:
            q = sh["seq"]; cur = G.window_draw(rng, q["poll"][0], q["poll"][1], q["poll"][2], q["poll"][3], 1)[0]; lags = {}
            for i in [x for x in q["order"] if x in S]:
                lags[i] = cur; cur += G.window_draw(rng, q["gap"][0], q["gap"][1], q["gap"][2], q["gap"][3], 1)[0]
        for i in S:
            d = lags[i] if "seq" in sh else lag_draw(rng, sh, i)
            if 0.0 <= tau + d < G.RECORD_S:
                execute(tau + d, i, 0, 1); rec += 1
        nshock += rec >= 2
    gen = list(range(len(tt)))
    while gen:
        nxt = []
        for k in gen:
            j, tk = ii[k], tt[k]
            for i in range(G.NI):
                nk = rng.poisson(B[i, j])
                if nk:
                    for dl in G.lomax_delay(rng, spec["c"][j], spec["g"][j], nk):
                        if tk + dl < G.RECORD_S:
                            first = len(tt); execute(tk + dl, i, 1, 2); nxt.extend(range(first, len(tt)))
        gen = nxt
    t = np.round(np.asarray(tt), 3); inst = np.asarray(ii); endo = np.asarray(endo); kind = np.asarray(kind)
    o = np.lexsort((inst, t))
    return t[o], inst[o], endo[o], kind[o], nshock

CANDS = {
    "base": {},
    "lagdir": {"shock.ilag": {0: ("unif", {}, 0.0, 1.0), 1: ("exp", {"scale": 0.5}, 1.5, 3.0), 2: ("beta", {"a": 3.0, "b": 2.0}, 3.0, 5.0)}},
    "fastlev": {"level": dict(form="semimarkov", sd=.77, tau=1200)},
    "fastlev2": {"level": dict(form="jump", sd=.95, tau=600)},
    "seq": {"shock.seq": dict(order=[1, 0, 2], poll=("unif", {}, 0.0, 1.0), gap=("beta", {"a": 2.0, "b": 2.0}, 0.3, 2.0))},
    "seqb": {"shock.seq": dict(order=[2, 0, 1], poll=("exp", {"scale": 0.3}, 0.0, 1.0), gap=("exp", {"scale": 0.6}, 0.2, 2.0))},
    "seqL": {"shock.seq": dict(order=[1, 0, 2], poll=("unif", {}, 0.0, 0.5), gap=("beta", {"a": 2.0, "b": 2.0}, 1.0, 2.2))},
    "seqL2": {"shock.seq": dict(order=[2, 0, 1], poll=("exp", {"scale": 0.3}, 0.0, 0.6), gap=("exp", {"scale": 0.8}, 0.9, 2.2))},
    "combo": {"shock.ilag": {0: ("unif", {}, 0.0, 1.0), 1: ("exp", {"scale": 0.5}, 1.5, 3.0), 2: ("beta", {"a": 3.0, "b": 2.0}, 3.0, 5.0)},
              "shock.trig": dict(on=600.0, off=1800.0)},
    "combo2": {"shock.ilag": {2: ("exp", {"scale": 0.3}, 0.0, 1.2), 0: ("beta", {"a": 2.0, "b": 2.0}, 1.0, 3.0), 1: ("unif", {}, 2.5, 5.0)},
               "shock.trig": dict(on=300.0, off=1500.0)},
    "combo3": {"shock.ilag": {0: ("unif", {}, 0.0, 1.0), 1: ("exp", {"scale": 0.5}, 1.5, 3.0), 2: ("beta", {"a": 3.0, "b": 2.0}, 3.0, 5.0)},
               "shock.trig": dict(on=400.0, off=4000.0)},
    "combo4": {"shock.ilag": {2: ("exp", {"scale": 0.3}, 0.0, 1.2), 0: ("beta", {"a": 2.0, "b": 2.0}, 1.0, 3.0), 1: ("unif", {}, 2.5, 5.0)},
               "shock.trig": dict(on=240.0, off=3000.0)},
    "trigclus": {"shock.trig": dict(on=600.0, off=1800.0)},
}

def make(out, base, cand, seed):
    spec = copy.deepcopy(G.SPECS[base])
    for k, v in CANDS[cand].items():
        if k.startswith("shock."):
            spec["shock"][k[6:]] = v
        else:
            spec[k] = v
    sim = simulate(spec, np.random.default_rng(seed))
    out = Path(out); G.write_record(out, sim[0], sim[1])
    rec = G.truth_record(spec, *sim)
    rec["shock"] = {k: (str(v) if k in ("ilag", "seq") else v) for k, v in rec["shock"].items()}
    (out / "truth.json").write_text(json.dumps(rec, indent=1))
    print(out.name, rec["n_trades"], round(rec["reflexivity"], 3), np.round(rec["shock_fraction"], 3), np.round(rec["endogenous_fraction"], 3))

if __name__ == "__main__":
    make(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]))

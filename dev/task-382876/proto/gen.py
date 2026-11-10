"""Probe generator: #393492's model, but the decisions evoked by a trade depend on the trade's CAUSE:
trades of exogenous decisions evoke Poisson(B0[i,j]), trades of evoked decisions Poisson(B1[i,j])."""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
sp_ = importlib.util.spec_from_file_location("g393", str(Path(__file__).resolve().parents[3] / "tasks/task-393492/tests/generate_data.py"))
g = importlib.util.module_from_spec(sp_); sp_.loader.exec_module(g)
D, T_END, DAY = 3, g.T_END, g.DAY
mix = g._mix

SPECS = {
 "p1": dict(seed=71, B1=[[.20,.05,.00],[.05,.16,.03],[.00,.08,.18]], B0=[[.38,.14,.05],[.12,.32,.08],[.05,.15,.34]],
            c=[4, 9, 6], g=[.5, .7, .6], m=[.0011, .0010, .0011], amp=[.6, .4, .7], peak=[15, 16, 14],
            level=dict(form="jump", sd=.6, tau=1800), burst=dict(p=.25, law="poisson", nu=2.0, mix=mix(.8), delay="exp", scale=.6)),
 "p2": dict(seed=72, B1=[[.26,.03,.03],[.03,.22,.05],[.05,.03,.22]], B0=[[.42,.10,.06],[.08,.40,.12],[.10,.06,.38]],
            c=[3, 7, 14], g=[.4, .6, .8], m=[.0008, .0009, .0008], amp=[.5, .7, .4], peak=[16, 15, 17],
            level=dict(form="logou", sd=.55, tau=2400), burst=dict(p=.20, law="geom", nmean=3.0, mix=mix(.7), delay="unif")),
 "p3": dict(seed=73, B1=[[.12,.10,.00],[.03,.06,.03],[.08,.05,.14]], B0=[[.30,.20,.04],[.10,.20,.08],[.16,.12,.28]],
            c=[5, 3.5, 11], g=[.6, .45, .75], m=[.0012, .0013, .0011], amp=[.9, .9, .7], peak=[14, 15, 16],
            level=dict(form="semimarkov", sd=.65, tau=2000), burst=dict(p=.30, law="fixed", nmax=5, mix=mix(.85), delay="beta", a=2.0, b=3.0)),
 "p4": dict(seed=74, B1=[[.18,.06,.00],[.06,.15,.06],[.00,.09,.18]], B0=[[.30,.12,.03],[.10,.26,.10],[.03,.14,.30]],
            c=[9, 2.5, 4], g=[.8, .45, .6], m=[.0011, .0010, .0010], amp=[.3, .7, .9], peak=[12, 18, 15],
            level=dict(form="logou", sd=.6, tau=2000), burst=dict(p=.22, law="geom", nmean=3.2, mix=mix(.6), delay="unif")),
}

def simulate(spec, rng):
    B0 = np.asarray(spec["B0"]); B1 = np.asarray(spec["B1"]); bl = spec["burst"]
    times, inst, cause = [], [], []
    def add_burst(t0, i, base):
        if rng.uniform() < bl["p"]:
            nf = g.burst_size(rng, bl)
            regs = rng.choice(D, nf, p=bl["mix"][i])
            for r, dl in zip(regs, g.burst_delays(rng, bl, nf)):
                if t0 + dl < T_END:
                    times.append(t0 + dl); inst.append(int(r)); cause.append(base + 1)
    for i in range(D):
        ts, lv = g.level_path(rng, spec["level"])
        lam_max = lv.max() * spec["m"][i] * (1.0 + spec["amp"][i]) * 1.0001
        n = rng.poisson(lam_max * T_END)
        x = np.sort(rng.uniform(0.0, T_END, n))
        reg = np.searchsorted(ts, x, side="right") - 1
        lam = lv[reg] * spec["m"][i] * g.shape((x % DAY) / 3600.0, spec["amp"][i], spec["peak"][i])
        keep = rng.uniform(0.0, 1.0, n) < lam / lam_max
        for t0 in x[keep]:
            times.append(t0); inst.append(i); cause.append(0)
            add_burst(t0, i, 0)
    frontier = list(range(len(times)))
    while frontier:
        nxt = []
        for k in frontier:
            j, tk = inst[k], times[k]
            Bm = B0 if cause[k] < 2 else B1
            for i in range(D):
                nc = rng.poisson(Bm[i, j])
                if nc:
                    for dl in g.lomax_delays(rng, spec["c"][j], spec["g"][j], nc):
                        if tk + dl < T_END:
                            times.append(tk + dl); inst.append(i); cause.append(2); nxt.append(len(times) - 1)
                            n0 = len(times); add_burst(tk + dl, i, 2); nxt.extend(range(n0, len(times)))
        frontier = nxt
    times = np.round(np.asarray(times), 3); inst = np.asarray(inst); cause = np.asarray(cause)
    o = np.lexsort((inst, times))
    return times[o], inst[o], cause[o]

def truth(spec, inst, cause):
    bl = spec["burst"]
    M = bl["p"] * g.burst_mean(bl) * np.asarray(bl["mix"]).T
    A1 = (np.eye(D) + M) @ np.asarray(spec["B1"]); A0 = (np.eye(D) + M) @ np.asarray(spec["B0"])
    Bp = None
    return dict(B0=spec["B0"], B1=spec["B1"], R=float(max(abs(np.linalg.eigvals(A1)))),
                R0=float(max(abs(np.linalg.eigvals(A0)))),
                f=[float(np.isin(cause[inst == i], (2, 3)).mean()) for i in range(D)],
                exo_share=float(np.isin(cause, (0, 1)).mean()), n=int(len(inst)))

if __name__ == "__main__":
    out = Path(sys.argv[1]); names = sys.argv[2:] or list(SPECS)
    for nm in names:
        sp = SPECS[nm]; t, c, ca = simulate(sp, np.random.default_rng(sp["seed"]))
        g.write_dataset(out / nm, t, c)
        tr = truth(sp, c, ca); (out / nm / "truth.json").write_text(json.dumps(tr, indent=1))
        print(nm, tr["n"], "R=%.3f R0=%.3f" % (tr["R"], tr["R0"]), "f", np.round(tr["f"], 3), "exo", round(tr["exo_share"], 3))

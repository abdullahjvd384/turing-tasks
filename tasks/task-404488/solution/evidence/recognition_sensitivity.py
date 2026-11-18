"""Recognition sensitivity: how far do the realised scored quantities move under departures from the stated
recognition rule that a real venue could show?

Stated rule (tests/generate_data.py): every print on a pair after the first is a cut (read as a new parent order)
with probability 1 - delta if its decision differs from the previous print's on that pair and with probability eps
if it is the same, drawn independently per print given that comparison; a cut ends, 0.05 s later, the liveness of
every earlier trade on the pair that is still live. Departures, each simulated with the generator's own simulator
and the same random numbers (events on one stream, recognition draws on a second stream, seed + 7), changed only in
the recognition step:
  clustered jitter     misreads of a decision's own prints cluster by decision: half of the decisions (drawn once
                       per decision) misread at rate 2 eps, the other half never, so the mean rate is eps as stated;
  persistent clip      a coinciding clip belongs to a PAIR of decisions: whether a print of decision d that follows a
                       print of decision d' is read as continuing is drawn once per ordered pair (d', d) and reused;
  latency 0.02-0.2 s   the delay between a cut and the end of the liveness it causes is drawn uniformly on 0.02-0.2 s
                       per cut instead of the stated 0.05 s (reactions keep their 0.05-s latency).
The potential matrix A = (I + M) B does not depend on liveness, so only the realised endogenous fractions f and
abandoned shares q can move. Each hidden specification is simulated with its seed and two fresh realisations
(seed + 1000 k, k = 0, 1, 2). Printed: the mean over the three realisations of the change of f and q from the stated
rule (largest |change| over the three instruments) and the realisation spread of q under the stated rule.
Pre-registered ship rule (PROJECT_LOG section 14): every |mean change of q| at most 0.5 x TOL_Q.

usage: python recognition_sensitivity.py OUT.txt
"""
import heapq
import importlib.util
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec_ = importlib.util.spec_from_file_location("gen", os.path.join(HERE, "..", "..", "tests", "generate_data.py"))
G = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(G)
D, LAT, DAY, EXO, EVO = G.D, G.LAT, G.DAY, G.EXO, G.EVO

RULES = ["stated", "clustered jitter", "persistent clip", "latency 0.02-0.2 s"]


def simulate(spec, rng, rng_rec, rule):
    """tests/generate_data.py simulate(), with the recognition step of `rule` (recognition draws on rng_rec)."""
    t_end = spec["days"] * DAY
    B = np.asarray(spec["B"], float)
    bl = spec["burst"]
    mix = np.asarray(bl["mix"], float)
    eps, delta = spec["recog"]["eps"], spec["recog"]["delta"]
    heap, seq, ndec = [], 0, 0
    cbr, cv = G.level_path(rng, spec["level"]["common"], t_end)
    for i in range(D):
        br, v = G.level_path(rng, spec["level"]["idio"], t_end)
        lmax = cv.max() * v.max() * spec["m"][i] * (1 + spec["amp"][i])
        x = np.sort(rng.uniform(0, t_end, rng.poisson(lmax * t_end)))
        lam = (cv[np.searchsorted(cbr, x, side="right") - 1] * v[np.searchsorted(br, x, side="right") - 1]
               * spec["m"][i] * G.day_shape((x % DAY) / 3600.0, spec["amp"][i], spec["peak"][i]))
        x = x[rng.uniform(size=x.size) < lam / lmax]
        for t0 in x:
            heapq.heappush(heap, (float(t0), seq, i, EXO, True, ndec, -1))
            seq += 1; ndec += 1
    times, inst, kind, sup = [], [], [], []
    live = [[] for _ in range(D)]
    lastdec = [-1] * D
    jitter, pairdraw = {}, {}
    while heap:
        t, _, i, k, primary, d, par = heapq.heappop(heap)
        if t >= t_end:
            break
        if par >= 0 and sup[par] <= t:
            continue
        x = len(times)
        times.append(t); inst.append(i); kind.append(k); sup.append(np.inf)
        u = rng_rec.uniform()
        if lastdec[i] < 0:
            new = True
        elif lastdec[i] == d:
            if rule == "clustered jitter":
                if d not in jitter:
                    jitter[d] = rng_rec.uniform() < 0.5
                new = jitter[d] and u < min(2 * eps, 1.0)
            else:
                new = u < eps
        else:
            if rule == "persistent clip":
                key = (lastdec[i], d)
                if key not in pairdraw:
                    pairdraw[key] = u >= delta
                new = pairdraw[key]
            else:
                new = u >= delta
        lastdec[i] = d
        if new:
            lat = rng_rec.uniform(0.02, 0.2) if rule == "latency 0.02-0.2 s" else LAT
            for y in live[i]:
                sup[y] = t + lat
            live[i] = [x]
        else:
            live[i].append(x)
        if primary and rng.uniform() < bl["p"]:
            n = G.legs_draw(rng, bl)
            for r, dl in zip(rng.choice(D, n, p=mix[i]), G.window_draw(rng, bl["delay"], G.LEG_LO, G.LEG_HI, n)):
                heapq.heappush(heap, (t + dl, seq, int(r), k, False, d, -1)); seq += 1
        for i2 in range(D):
            ne = rng.poisson(B[i2, i])
            for dl in G.lomax_draw(rng, spec["c"][i], spec["g"][i], ne):
                heapq.heappush(heap, (t + dl, seq, i2, EVO, True, ndec, x)); seq += 1; ndec += 1
    t, inst, kind, sup = np.asarray(times), np.asarray(inst), np.asarray(kind), np.asarray(sup)
    f = np.array([(kind[inst == j] == EVO).mean() for j in range(D)])
    q = np.array([np.mean(1 - G.lomax_cdf(sup[inst == j] - t[inst == j], spec["c"][j], spec["g"][j]))
                  for j in range(D)])
    return f, q


def main(out):
    names = [n for n in G.SPECS if n.startswith("hidden/")]
    L = [__doc__.split("usage:")[0].rstrip(), "",
         "file      | rule                 | mean change of f (worst instrument) | mean change of q (worst instrument)"
         " | realisation sd of q"]
    worst = {r: [0.0, 0.0] for r in RULES[1:]}
    for name in names:
        sp = G.SPECS[name]
        res = {}
        for rule in RULES:
            fs, qs = [], []
            for kk in range(3):
                seed = sp["seed"] + 1000 * kk
                f, q = simulate(sp, np.random.default_rng(seed), np.random.default_rng(seed + 7), rule)
                fs.append(f); qs.append(q)
            res[rule] = (np.array(fs), np.array(qs))
        f0, q0 = res["stated"]
        sdq = float(q0.std(axis=0, ddof=1).max())
        for rule in RULES[1:]:
            f1, q1 = res[rule]
            df = (f1 - f0).mean(axis=0); dq = (q1 - q0).mean(axis=0)
            jf, jq = int(np.argmax(np.abs(df))), int(np.argmax(np.abs(dq)))
            worst[rule][0] = max(worst[rule][0], abs(df[jf])); worst[rule][1] = max(worst[rule][1], abs(dq[jq]))
            L.append(f"{name.split('/')[1].replace('dataset_', 'hidden_'):9s} | {rule:20s} | {df[jf]:+.4f} (pair {jf})"
                     f"                      | {dq[jq]:+.4f} (pair {jq})                      | {sdq:.4f}")
        print(name, "done", flush=True)
    L += ["", "worst over the six hidden specifications (|mean change|): f / q"]
    L += [f"  {rule:20s}  f {worst[rule][0]:.4f}   q {worst[rule][1]:.4f}" for rule in RULES[1:]]
    open(out, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])

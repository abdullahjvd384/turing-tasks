"""Recognition sensitivity: how far do the realised scored quantities move if the reacting traders misread which
prints on a pair belong to the parent order they follow?

The stated model is the limit of perfect recognition: execution bots split each decision evenly, so every child of
a decision on a pair shows the same size (clip) and side on the public trade feed (which the record omits), and the
reacting traders link a pair's prints by clip and side. Two departures are simulated with tests/generate_data.py's
own simulator, changed only in the key by which a print on a pair is matched against the parent order currently
followed there:
  delta : (inside the mechanism) when a decision first prints on a pair while another decision's run is followed
          there, its clip and side coincide with that run's with probability delta (round lots); all its prints on
          that pair are then read as a continuation of the followed parent and supersede nothing.
  eps   : (outside the mechanism: children of varying size from randomised slicing, or children that fill at
          several prices) each further trade (child) is read as a NEW parent with probability eps; it then
          supersedes the run it interrupts, and the next regular child of its decision supersedes it in turn.
eps = 1 is the latest-print (Wold) rule: every print supersedes. The potential matrix A = (I + M) B does not depend
on liveness, so only the realised endogenous fractions f and abandoned shares q can move. Each hidden specification
is simulated with its seed and two fresh realisations (seed + 1000 k, k = 0, 1, 2); recognition draws use a separate
random stream (seed + 7), so every rule starts from the same random numbers. Printed: the mean over the three
realisations of the change of f and q from perfect recognition (largest |change| over the three instruments), and
the realisation spread of q under perfect recognition (largest standard deviation over instruments) for scale.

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

RULES = [("perfect", 0.0, 0.0), ("eps 0.05", 0.05, 0.0), ("eps 0.10", 0.10, 0.0), ("delta 0.05", 0.0, 0.05),
         ("delta 0.10", 0.0, 0.10), ("eps+delta 0.10", 0.10, 0.10), ("latest print (eps 1)", 1.0, 0.0)]


def simulate(spec, rng, rng_rec, eps, delta):
    """tests/generate_data.py simulate(), with a perceived parent key per print on its pair."""
    t_end = spec["days"] * DAY
    B = np.asarray(spec["B"], float)
    bl = spec["burst"]
    mix = np.asarray(bl["mix"], float)
    heap, seq, ndec = [], 0, 0
    for i in range(D):
        br, v = G.level_path(rng, spec["level"], t_end)
        lmax = v.max() * spec["m"][i] * (1 + spec["amp"][i])
        x = np.sort(rng.uniform(0, t_end, rng.poisson(lmax * t_end)))
        lam = v[np.searchsorted(br, x, side="right") - 1] * spec["m"][i] * \
            G.day_shape((x % DAY) / 3600.0, spec["amp"][i], spec["peak"][i])
        x = x[rng.uniform(size=x.size) < lam / lmax]
        for t0 in x:
            heapq.heappush(heap, (float(t0), seq, i, EXO, True, ndec, -1))
            seq += 1; ndec += 1
    times, inst, kind, sup = [], [], [], []
    live = [[] for _ in range(D)]          # prints of the parent order currently followed on each pair
    live_key = [None] * D
    pair_key = {}                          # (decision, pair) -> key its regular prints are read under
    fresh = -1
    while heap:
        t, _, i, k, primary, d, par = heapq.heappop(heap)
        if t >= t_end:
            break
        if par >= 0 and sup[par] + LAT <= t:
            continue
        x = len(times)
        times.append(t); inst.append(i); kind.append(k); sup.append(np.inf)
        if (d, i) not in pair_key:
            coincide = live_key[i] is not None and live_key[i] != d and delta > 0 and rng_rec.uniform() < delta
            pair_key[(d, i)] = live_key[i] if coincide else d
        key = pair_key[(d, i)]
        if not primary and eps > 0 and rng_rec.uniform() < eps:
            key = fresh; fresh -= 1
        if live[i] and live_key[i] != key:
            for y in live[i]:
                sup[y] = t
            live[i] = [x]
        else:
            live[i].append(x)
        live_key[i] = key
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
    q = np.array([np.mean(1 - G.lomax_cdf(sup[inst == j] + LAT - t[inst == j], spec["c"][j], spec["g"][j]))
                  for j in range(D)])
    return f, q


def main(out):
    names = [n for n in G.SPECS if n.startswith("hidden/")]
    L = [__doc__.split("usage:")[0].rstrip(), "",
         "file      | rule                 | mean change of f (worst instrument) | mean change of q (worst instrument)"
         " | realisation sd of q"]
    worst = {r[0]: [0.0, 0.0] for r in RULES}
    for name in names:
        sp = G.SPECS[name]
        res = {}
        for lab, eps, delta in RULES:
            fs, qs = [], []
            for kk in range(3):
                seed = sp["seed"] + 1000 * kk
                f, q = simulate(sp, np.random.default_rng(seed), np.random.default_rng(seed + 7), eps, delta)
                fs.append(f); qs.append(q)
            res[lab] = (np.array(fs), np.array(qs))
        f0, q0 = res["perfect"]
        sdq = float(q0.std(axis=0, ddof=1).max())
        for lab, _, _ in RULES[1:]:
            f1, q1 = res[lab]
            df = (f1 - f0).mean(axis=0); dq = (q1 - q0).mean(axis=0)
            jf, jq = int(np.argmax(np.abs(df))), int(np.argmax(np.abs(dq)))
            worst[lab][0] = max(worst[lab][0], abs(df[jf])); worst[lab][1] = max(worst[lab][1], abs(dq[jq]))
            L.append(f"{name.split('/')[1].replace('dataset_', 'hidden_'):9s} | {lab:20s} | {df[jf]:+.4f} (pair {jf})"
                     f"                      | {dq[jq]:+.4f} (pair {jq})                      | {sdq:.4f}")
        print(name, "done", flush=True)
    L += ["", "worst over the six hidden specifications (|mean change|): f / q"]
    L += [f"  {lab:20s}  f {worst[lab][0]:.4f}   q {worst[lab][1]:.4f}" for lab, _, _ in RULES[1:]]
    open(out, "w", encoding="utf-8", newline="\n").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])

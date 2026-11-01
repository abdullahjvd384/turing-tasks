"""Prototype generator: three neurons, Hawkes coupling with short-term synaptic depression.

Times in milliseconds. Blocks (recording sweeps) of BLOCK ms; artifact gaps inside blocks.
  lambda_i(t) = L_i(t) m_i s_i(tau) + sum_j sum_{spikes k of j} A[i,j] e_k g_j(t - t_k)
  e_k = efficacy of the presynaptic neuron j at the time of spike k (before the spike), set by j's
        own earlier spikes (recorded or not); 1 after 500 ms without a spike of j.
Simulated in time order with a heap (each spike's efficacy is known when it is processed).
"""
import heapq
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np

D = 3
L_CUT = 600.0
N_BLK = 24
BLOCK = 120000.0
GAP = 30000.0
STRIDE = BLOCK + GAP


def lomax_delays(rng, c, g, n):
    z = 1.0 - (1.0 + L_CUT / c) ** (-g)
    return c * ((1.0 - rng.uniform(0.0, 1.0, n) * z) ** (-1.0 / g) - 1.0)


def shape(tau, depth, skew):
    x = 2.0 * tau / BLOCK - 1.0
    return (1.0 + depth * x * x + skew * x) / (1.0 + depth / 3.0)


def level_paths(rng, sd, dwell):
    paths = {}
    for b in range(N_BLK):
        for i in range(D):
            ts = [0.0]
            while True:
                t = ts[-1] + rng.exponential(dwell)
                if t >= BLOCK:
                    break
                ts.append(t)
            lv = np.exp(sd * rng.normal(0.0, 1.0, len(ts)) - 0.5 * sd * sd)
            paths[b, i] = (np.asarray(ts), lv)
    return paths


def make_artifacts(rng, frac):
    target = frac * N_BLK * BLOCK
    out, total = [], 0.0
    while total < target:
        b = int(rng.integers(N_BLK))
        ln = float(rng.uniform(500, 3000))
        st = float(rng.uniform(1000, BLOCK - ln - 1000))
        a, e = b * STRIDE + st, b * STRIDE + st + ln
        if any(not (e + 500 < a2 or a - 500 > e2) for a2, e2 in out):
            continue
        out.append((a, e)); total += ln
    return sorted(out)


class Efficacy:
    """Efficacy of one neuron's synapses; form and parameters per dataset."""
    def __init__(self, form, par):
        self.form, self.par = form, par
        self.x, self.tl = 1.0, -1e18
        self.hist = deque()

    def at_spike(self, t):
        f, p = self.form, self.par
        if f == "resource":                       # x -> x(1-U) at a spike, linear recovery 1/T per ms
            x = min(1.0, self.x + (t - self.tl) / p["T"])
            self.x, self.tl = x * (1.0 - p["U"]), t
            return x
        if f == "agefactor":                      # product over spikes of age < T of 1 - U (1 - age/T)
            while self.hist and t - self.hist[0] >= p["T"]:
                self.hist.popleft()
            e = 1.0
            for s in self.hist:
                e *= 1.0 - p["U"] * (1.0 - (t - s) / p["T"])
            self.hist.append(t)
            return e
        if f == "count":                          # 1 / (1 + kappa * number of spikes in the last W ms)
            while self.hist and t - self.hist[0] >= p["W"]:
                self.hist.popleft()
            e = 1.0 / (1.0 + p["kappa"] * len(self.hist))
            self.hist.append(t)
            return e
        raise ValueError(f)


def simulate(spec, rng):
    A = np.asarray(spec["A"], float)
    m = np.asarray(spec["m"], float) / 1000.0        # Hz -> per ms
    paths = level_paths(rng, spec["lev_sd"], spec["dwell"])
    heap = []
    for b in range(N_BLK):
        t0 = b * STRIDE
        for i in range(D):
            ts, lv = paths[b, i]
            grid = np.linspace(0, BLOCK, 2001)
            lam_max = lv.max() * m[i] * shape(grid, spec["depth"][i], spec["skew"][i]).max() * 1.0001
            n = rng.poisson(lam_max * BLOCK)
            tau = rng.uniform(0, BLOCK, n)
            reg = np.searchsorted(ts, tau, side="right") - 1
            keep = rng.uniform(0, 1, n) < lv[reg] * m[i] * shape(tau, spec["depth"][i], spec["skew"][i]) / lam_max
            for x in tau[keep]:
                heap.append((t0 + float(x), i, 0))
    heapq.heapify(heap)
    eff = {}
    times, types, trig, effs = [], [], [], []
    while heap:
        t, j, tr = heapq.heappop(heap)
        b = int(t // STRIDE)
        if (b, j) not in eff:
            eff[b, j] = Efficacy(spec["form"], spec["dep"][j])
        e = eff[b, j].at_spike(t)
        times.append(t); types.append(j); trig.append(tr); effs.append(e)
        close = b * STRIDE + BLOCK
        for i in range(D):
            nc = rng.poisson(A[i, j] * e)
            if nc:
                for dl in lomax_delays(rng, spec["c"][j], spec["g"][j], nc):
                    tc = t + dl
                    if tc < close:
                        heapq.heappush(heap, (tc, i, 1))
        if len(times) > 3_000_000:
            raise RuntimeError("runaway")
    times = np.round(np.asarray(times), 3); types = np.asarray(types); trig = np.asarray(trig, bool)
    effs = np.asarray(effs)
    order = np.lexsort((types, times))
    times, types, trig, effs = times[order], types[order], trig[order], effs[order]
    arts = make_artifacts(rng, spec["art_frac"])
    rec = np.ones(len(times), bool)
    for a, e in arts:
        rec &= ~((times >= a) & (times < e))
    return dict(times=times[rec], types=types[rec], trig=trig[rec], effs_all=effs, types_all=types,
                artifacts=arts, n_total=int(len(times)), n_unrecorded=int((~rec).sum()))


def truth(spec, sim):
    A = np.asarray(spec["A"], float)
    eff_mean = [float(sim["effs_all"][sim["types_all"] == j].mean()) for j in range(D)]
    Aeff = A * np.asarray(eff_mean)[None, :]
    return {"response_matrix": A.tolist(),
            "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(A)))),
            "evoked_fraction": [float(sim["trig"][sim["types"] == i].mean()) for i in range(D)],
            "mean_efficacy": eff_mean,
            "rho_effective": float(np.max(np.abs(np.linalg.eigvals(Aeff)))),
            "n_recorded": int(len(sim["times"])),
            "n_by_neuron": np.bincount(sim["types"], minlength=D).tolist(),
            "n_unrecorded": sim["n_unrecorded"]}


def write(folder, sim, prefix=""):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{prefix}blocks.csv", "w", newline="\n") as fh:
        fh.write("block,start,end\n")
        for b in range(N_BLK):
            fh.write(f"{b},{b * STRIDE:.3f},{b * STRIDE + BLOCK:.3f}\n")
    with open(folder / f"{prefix}artifacts.csv", "w", newline="\n") as fh:
        fh.write("start,end\n")
        for a, e in sim["artifacts"]:
            fh.write(f"{a:.3f},{e:.3f}\n")
    with open(folder / f"{prefix}spikes.csv", "w", newline="\n") as fh:
        fh.write("time,neuron\n")
        for t, c in zip(sim["times"], sim["types"]):
            fh.write(f"{t:.3f},{c}\n")


SPECS = {
    "p1": dict(seed=1, lev_sd=0.6, dwell=700, A=[[.60, .15, .00], [.20, .50, .10], [.00, .25, .55]], c=[2, 5, 3], g=[.5, .7, .6],
               m=[2.0, 1.6, 1.8], depth=[3, 2, 4], skew=[0, .5, -.5], art_frac=.06,
               form="resource", dep=[dict(U=.45, T=350), dict(U=.35, T=250), dict(U=.5, T=450)]),
    "p2": dict(seed=2, lev_sd=0.55, dwell=1000, A=[[.80, .10, .10], [.10, .70, .15], [.15, .10, .75]], c=[1, 4, 8], g=[.4, .6, .8],
               m=[1.2, 1.4, 1.0], depth=[2, 3, 2], skew=[.8, 0, .3], art_frac=.08,
               form="agefactor", dep=[dict(U=.5, T=400), dict(U=.4, T=300), dict(U=.55, T=450)]),
    "p3": dict(seed=3, lev_sd=0.65, dwell=500, A=[[.45, .30, .00], [.00, .30, .00], [.30, .15, .40]], c=[3, 2, 6], g=[.6, .5, .7],
               m=[2.0, 2.6, 1.6], depth=[3, 4, 2], skew=[0, -.5, .6], art_frac=.10,
               form="count", dep=[dict(kappa=.6, W=300), dict(kappa=.5, W=250), dict(kappa=.7, W=400)]),
    "p4": dict(seed=4, lev_sd=0.6, dwell=800, A=[[.95, .20, .05], [.25, .85, .10], [.10, .20, .90]], c=[2, 3, 5], g=[.5, .6, .7],
               m=[0.8, 0.7, 0.9], depth=[2, 2, 3], skew=[0, .4, -.4], art_frac=.06,
               form="resource", dep=[dict(U=.55, T=450), dict(U=.5, T=400), dict(U=.6, T=480)]),
    "p5": dict(seed=5, lev_sd=0.6, dwell=600, A=[[.90, .25, .00], [.15, .80, .20], [.10, .15, .85]], c=[1.5, 4, 2.5], g=[.45, .65, .55],
               m=[1.0, 0.9, 0.8], depth=[3, 2, 2], skew=[.5, 0, .5], art_frac=.07,
               form="count", dep=[dict(kappa=.9, W=450), dict(kappa=.8, W=400), dict(kappa=1.0, W=480)]),
}

if __name__ == "__main__":
    out = Path(sys.argv[1])
    names = sys.argv[2:] or list(SPECS)
    allt = {}
    for nm in names:
        spec = SPECS[nm]
        sim = simulate(spec, np.random.default_rng(spec["seed"]))
        write(out / nm, sim)
        allt[nm] = truth(spec, sim)
        print(nm, json.dumps({k: (np.round(v, 3).tolist() if isinstance(v, list) else round(v, 3) if isinstance(v, float) else v)
                              for k, v in allt[nm].items()}))
    with open(out / f"truth_{'_'.join(names)}.json", "w", newline="\n") as fh:
        json.dump(allt, fh, indent=1)

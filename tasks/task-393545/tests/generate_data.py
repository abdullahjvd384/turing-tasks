"""Synthetic spike-train generator for depressing-synapse-coupling (task #393545).

Generative model (per dataset: D = 3 neurons, N_BLK = 24 recording blocks of 120 s; times in milliseconds):

  lambda_i(t) = 1{t in a block} * [ L_i(t) m_i s_i(tau) + sum_j sum_{spikes k of j, t_k < t} A[i, j] e_k g_j(t - t_k) ]

  * g_j: spike-transmission filter of neuron j's spikes, an alpha function with latency (Rall 1967):
      g_j(s) proportional to (s - d_j) exp(-(s - d_j) / tau_j) for d_j <= s <= 100 ms, zero otherwise, with the
      latency d_j in [2, 4] ms and the time to peak after onset tau_j in [1.5, 6] ms (peak 3.5-10 ms after the
      presynaptic spike, more than 99 % of the mass within 50 ms).
  * refractoriness: the intensity of neuron i is multiplied by its excitability h_i(t), a function of the time
      u since its own latest spike: h = 0 for u < REFR = 2 ms (absolute refractory period), h = (u - 2) / 3 for
      2 <= u < RECOV = 5 ms (relative refractory period), h = 1 afterwards (exact thinning: a candidate spike is kept
      with probability h; a removed spike is not recorded, does not change the efficacy and evokes nothing).
      A[i, j] is the integral of the contribution A[i, j] e g_j, i.e. the expected number evoked at full
      excitability.
  * e_k: synaptic efficacy of the presynaptic neuron j at the time of its spike k (before the spike), set by
      neuron j's own earlier spikes in the same block, recorded or not (short-term depression). One form per
      dataset, parameters per neuron:
        resource : a resource x starts at 1, e_k = x(t_k-), then x -> x (1 - U) at every spike and recovers
                   linearly at rate 1/T per ms up to 1 (Tsodyks-Markram depression with linear recovery);
        agefactor: e_k = prod over earlier spikes of age a < T of (1 - U (1 - a/T));
        count    : e_k = 1 / (1 + kappa n), n = number of earlier spikes in the preceding W ms.
      Every form gives e = 1 when the neuron did not spike in the preceding 500 ms (T, W <= 500), never
      increases when an earlier spike is added, and never decreases between spikes.
      A[i, j] is the expected number of neuron-i spikes evoked by a neuron-j spike at efficacy 1 and full
      excitability; self-coupling A[i, i] <= 0.75 (autapses and intrinsic burst firing); rho(A) may exceed 1 through
      the cross-coupling of the network (depression keeps it stable).
  * blocks: block b runs from b * 150000 to b * 150000 + 120000 ms; intensities are zero outside blocks, so
      spikes never evoke spikes in a later block (and efficacies are fully recovered at every block start).
  * background: m_i (Hz) times a within-block shape s_i (mean 1, identical in every block) times an excitability
      LEVEL L_i(t): a hidden Markov jump process per (block, neuron), drawn at the block start and again at the
      times of a Poisson process with mean spacing `dwell` ms, each time independently from a lognormal law with
      mean 1 and log-sd lev_sd: corr(L(t), L(t+u)) = exp(-u / dwell) >= 1 - u / 420 for dwell >= 420. hidden_3 and
      hidden_5 use a log-Ornstein-Uhlenbeck level instead (log L a stationary Gaussian AR(1) on a 10-ms grid with
      correlation time `dwell`; corr(L(t), L(t+u)) = (exp(s^2 r) - 1) / (exp(s^2) - 1), r = exp(-u / dwell), which
      is >= 1 - u / 420 for every u at s = 0.6 and dwell >= 1200 ms; checked in solution/evidence/facts.txt).
  * artifacts: rejected intervals inside blocks (0.5-3 s each); spikes inside them still occur, deplete the
      efficacy and evoke spikes, but are not recorded.

Simulation runs in time order with a heap: background spikes are drawn first (thinning), then the earliest
pending spike is popped, its efficacy computed from its neuron's realised history (every earlier spike of that
neuron has already been popped), and its children drawn (Poisson(A[i, j] e) per target, delays from g_j). Every
spike carries its cause, so the evoked fraction is the realised share of evoked spikes among the recorded spikes.

This file is the source of every expected value the verifier uses: tests/data/ground_truth.json (generating A,
its spectral radius, realised evoked fractions) is written by main() together with the hidden and development
datasets. Nothing is fitted. With numpy 1.26.4 a run reproduces every file byte for byte.

Usage:
  python generate_data.py <out_dir> [--dev-truth FILE] [--only NAME ...] [--seed-offset K]
      writes <out_dir>/environment/data/dataset_{1,2,3}/, <out_dir>/tests/data/hidden_{1..6}/ and
      <out_dir>/tests/data/ground_truth.json
"""
import heapq
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np

D = 3
L_CUT = 100.0
REFR = 2.0          # absolute refractory period (ms)
RECOV = 5.0         # end of the relative refractory period (ms): excitability (t - t_last - REFR) / (RECOV - REFR)
GRID = 0.05         # sampling interval of the recorded times (ms; 20 kHz)
N_BLK = 24
BLOCK = 120000.0
STRIDE = 150000.0
WIN = 500.0

# A: resting coupling (efficacy 1); lat, tau: filter latency and time constant (ms) per presynaptic neuron;
# m: background rate (Hz); depth, skew: within-block shape; lev_sd, dwell: level law; art_frac: artifact share;
# form, dep: efficacy form and its per-neuron parameters.
def _res(*p):
    return [dict(U=u, T=t) for u, t in p]


def _cnt(*p):
    return [dict(kappa=k, W=w) for k, w in p]


SPECS = {
    # development datasets (shipped to the agent, truth NOT shipped)
    "dev/dataset_1": dict(seed=11, lev_sd=0.6, dwell=800, A=[[.55, .20, .00], [.15, .45, .10], [.05, .20, .50]],
                          lat=[2.25, 3.25, 2.5], tau=[2.4, 4.2, 3.3], m=[1.6, 1.4, 1.5], depth=[3, 2, 4], skew=[0, .5, -.5], art_frac=.06,
                          form="resource", dep=_res((.45, 350), (.35, 250), (.50, 450))),
    "dev/dataset_2": dict(seed=12, lev_sd=0.55, dwell=1100, A=[[.64, .27, .21], [.21, .60, .26], [.26, .21, .64]],
                          lat=[2, 2.75, 3.75], tau=[1.5, 3.3, 5.1], m=[0.9, 0.8, 0.9], depth=[2, 3, 2], skew=[.8, 0, .3], art_frac=.08,
                          form="agefactor", dep=_res((.50, 400), (.40, 300), (.55, 450))),
    "dev/dataset_3": dict(seed=13, lev_sd=0.65, dwell=550, A=[[.40, .30, .00], [.00, .35, .00], [.25, .15, .45]],
                          lat=[2.5, 2.25, 3.25], tau=[3.3, 2.4, 4.2], m=[2.0, 2.4, 1.8], depth=[3, 4, 2], skew=[0, -.5, .6], art_frac=.10,
                          form="count", dep=_cnt((.6, 300), (.5, 250), (.7, 400))),
    # hidden datasets (verifier image only)
    "hidden/dataset_1": dict(seed=101, lev_sd=0.6, dwell=700, A=[[.65, .10, .15], [.20, .55, .00], [.05, .20, .60]],
                             lat=[2.25, 3, 2.5], tau=[2.4, 4.2, 3.3], m=[1.5, 1.3, 1.4], depth=[3, 2, 3], skew=[.3, -.3, 0], art_frac=.06,
                             form="resource", dep=_res((.40, 300), (.50, 400), (.35, 220))),
    "hidden/dataset_2": dict(seed=102, lev_sd=0.65, dwell=500, A=[[.62, .26, .14], [.22, .57, .26], [.14, .31, .60]],
                             lat=[2, 2.5, 3.75], tau=[1.5, 3.3, 5.1], m=[0.9, 1.0, 0.8], depth=[2, 3, 4], skew=[0, .5, -.5], art_frac=.05,
                             form="agefactor", dep=_res((.55, 450), (.45, 350), (.50, 400))),
    "hidden/dataset_3": dict(seed=103, level="ou", lev_sd=0.6, dwell=1200, A=[[.50, .25, .00], [.30, .55, .00], [.00, .00, .20]],
                             lat=[2.75, 2.25, 3.25], tau=[2.85, 1.95, 4.2], m=[1.6, 1.4, 2.4], depth=[3, 3, 4], skew=[0, 0, .4], art_frac=.08,
                             form="count", dep=_cnt((.8, 450), (.6, 300), (.4, 200))),
    "hidden/dataset_4": dict(seed=104, lev_sd=0.55, dwell=900, A=[[.75, .35, .15], [.35, .70, .20], [.20, .30, .74]],
                             lat=[2.5, 2.25, 3], tau=[3.3, 2.4, 4.2], m=[0.7, 0.7, 0.8], depth=[2, 2, 3], skew=[.5, 0, -.4], art_frac=.06,
                             form="resource", dep=_res((.55, 450), (.50, 400), (.60, 480))),
    "hidden/dataset_5": dict(seed=105, level="ou", lev_sd=0.6, dwell=1500, A=[[.40, .15, .00], [.15, .35, .15], [.00, .20, .45]],
                             lat=[3.25, 2.125, 2.5], tau=[5.1, 1.95, 3.3], m=[2.0, 1.8, 1.6], depth=[1, 2, 1], skew=[.6, .6, .5], art_frac=.10,
                             form="agefactor", dep=_res((.30, 250), (.40, 300), (.35, 480))),
    "hidden/dataset_6": dict(seed=106, lev_sd=0.7, dwell=450, A=[[.35, .75, .00], [.00, .35, .75], [.75, .00, .35]],
                             lat=[2.125, 2.75, 4], tau=[1.95, 3.75, 6], m=[1.2, 1.2, 1.2], depth=[3, 3, 3], skew=[0, 0, 0], art_frac=.07,
                             form="count", dep=_cnt((.9, 400), (1.0, 480), (.7, 350))),
}


def alpha_delays(rng, d, tau, n):
    """n draws from the alpha-function filter with latency d: d + Gamma(2, tau), truncated at L_CUT."""
    out = np.empty(0)
    while out.size < n:
        x = d + rng.gamma(2.0, tau, n)
        out = np.concatenate([out, x[x <= L_CUT]])
    return out[:n]


def shape(tau, depth, skew):
    x = 2.0 * tau / BLOCK - 1.0
    return (1.0 + depth * x * x + skew * x) / (1.0 + depth / 3.0)


OU_STEP = 10.0     # ms, grid of the log-Ornstein-Uhlenbeck level


def level_paths(rng, sd, dwell, kind="jump"):
    """Level path of every (block, neuron) as (start times of constant pieces, levels), mean 1, log-sd `sd`.
    jump: Markov jump (fresh lognormal draw at the block start and at Poisson times, mean spacing `dwell` ms);
    ou:   log-Ornstein-Uhlenbeck (Gaussian AR(1) of log L on a 10-ms grid, correlation time `dwell` ms), started
          stationary at each block start."""
    paths = {}
    if kind == "ou":
        n = int(BLOCK / OU_STEP); a = np.exp(-OU_STEP / dwell); ts = np.arange(n) * OU_STEP
        for b in range(N_BLK):
            for i in range(D):
                eps = rng.normal(0.0, 1.0, n)
                x = np.empty(n); x[0] = sd * eps[0]
                s_ = sd * np.sqrt(1.0 - a * a)
                for k in range(1, n):
                    x[k] = a * x[k - 1] + s_ * eps[k]
                paths[b, i] = (ts, np.exp(x - 0.5 * sd * sd))
        return paths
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
    def __init__(self, form, par):
        self.form, self.par = form, par
        self.x, self.tl = 1.0, -1e18
        self.hist = deque()

    def at_spike(self, t):
        f, p = self.form, self.par
        if f == "resource":
            x = min(1.0, self.x + (t - self.tl) / p["T"])
            self.x, self.tl = x * (1.0 - p["U"]), t
            return x
        if f == "agefactor":
            while self.hist and t - self.hist[0] >= p["T"]:
                self.hist.popleft()
            e = 1.0
            for s in self.hist:
                e *= 1.0 - p["U"] * (1.0 - (t - s) / p["T"])
            self.hist.append(t)
            return e
        if f == "count":
            while self.hist and t - self.hist[0] >= p["W"]:
                self.hist.popleft()
            e = 1.0 / (1.0 + p["kappa"] * len(self.hist))
            self.hist.append(t)
            return e
        raise ValueError(f)


def simulate(spec, rng):
    A = np.asarray(spec["A"], float)
    m = np.asarray(spec["m"], float) / 1000.0
    paths = level_paths(rng, spec["lev_sd"], spec["dwell"], spec.get("level", "jump"))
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
    last = {}
    times, types, trig, effs = [], [], [], []
    n_refractory = 0
    while heap:
        t, j, tr = heapq.heappop(heap)
        dt_own = t - last.get(j, -1e18)        # refractoriness: excitability h = 0 below REFR, linear to 1 at RECOV
        if dt_own < RECOV:
            h = max(0.0, (dt_own - REFR) / (RECOV - REFR))
            if rng.uniform() >= h:            # exact thinning by h: this spike does not occur
                n_refractory += 1
                continue
        last[j] = t
        b = int(t // STRIDE)
        if (b, j) not in eff:
            eff[b, j] = Efficacy(spec["form"], spec["dep"][j])
        e = eff[b, j].at_spike(t)
        times.append(t); types.append(j); trig.append(tr); effs.append(e)
        close = b * STRIDE + BLOCK
        for i in range(D):
            nc = rng.poisson(A[i, j] * e)
            if nc:
                for dl in alpha_delays(rng, spec["lat"][j], spec["tau"][j], nc):
                    tc = t + float(dl)
                    if tc < close:
                        heapq.heappush(heap, (tc, i, 1))
        if len(times) > 2_000_000:
            raise RuntimeError("runaway simulation")
    times = np.round(np.asarray(times) / GRID) * GRID; types = np.asarray(types); trig = np.asarray(trig, bool)
    effs = np.asarray(effs)
    order = np.lexsort((types, times))
    times, types, trig, effs = times[order], types[order], trig[order], effs[order]
    arts = make_artifacts(rng, spec["art_frac"])
    rec = np.ones(len(times), bool)
    for a, e in arts:
        rec &= ~((times >= a) & (times < e))
    return dict(times=times[rec], types=types[rec], trig=trig[rec], effs=effs, types_all=types, rec=rec,
                artifacts=arts, n_total=int(len(times)), n_unrecorded=int((~rec).sum()), n_refractory=n_refractory)


def truth_record(spec, sim):
    A = np.asarray(spec["A"], float)
    eff_mean = [float(sim["effs"][sim["types_all"] == j].mean()) for j in range(D)]
    Aeff = A * np.asarray(eff_mean)[None, :]
    return {
        "coupling_matrix": A.tolist(),
        # rounded to 12 digits: LAPACK builds differ in the last bits (Windows vs the Linux images)
        "spectral_radius": round(float(np.max(np.abs(np.linalg.eigvals(A)))), 12),
        "evoked_fraction": [float(sim["trig"][sim["types"] == i].mean()) for i in range(D)],
        "efficacy_form": spec["form"], "efficacy_params": spec["dep"],
        "mean_efficacy_at_spikes": eff_mean,
        "min_efficacy": float(sim["effs"].min()),
        "effective_spectral_radius": round(float(np.max(np.abs(np.linalg.eigvals(Aeff)))), 12),
        "kernel": {"family": "alpha function with latency on [d, 100] ms", "latency_ms": spec["lat"], "tau_ms": spec["tau"]},
        "refractory_ms": [REFR, RECOV], "n_refractory_losses": sim["n_refractory"], "time_grid_ms": GRID,
        "background_rate_hz": spec["m"], "shape_depth": spec["depth"], "shape_skew": spec["skew"],
        "level_process": ("log-Ornstein-Uhlenbeck (Gaussian AR(1) of log L on a 10-ms grid), stationary at each block start"
                          if spec.get("level") == "ou" else
                          "Markov jump: fresh lognormal draw at each block start and at Poisson switch times"),
        "level_sd": spec["lev_sd"], "level_mean_dwell_ms": spec["dwell"],
        "n_recorded": int(len(sim["times"])), "n_recorded_by_neuron": np.bincount(sim["types"], minlength=D).tolist(),
        "n_unrecorded": sim["n_unrecorded"], "artifact_frac": spec["art_frac"], "seed": spec["seed"],
    }


def write_dataset(folder, sim, prefix=""):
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
            fh.write(f"{t:.2f},{c}\n")


def main(out_dir, dev_truth_path=None, only=None, seed_offset=0):
    out_dir = Path(out_dir)
    hidden_truth, dev_truth = {}, {}
    for name, spec in SPECS.items():
        if only and name not in only:
            continue
        spec = dict(spec, seed=spec["seed"] + seed_offset)
        sim = simulate(spec, np.random.default_rng(spec["seed"]))
        kind, ds = name.split("/")
        if kind == "dev":
            write_dataset(out_dir / "environment" / "data" / ds, sim)
            dev_truth[ds] = rec = truth_record(spec, sim)
        else:
            ds = ds.replace("dataset_", "hidden_")
            write_dataset(out_dir / "tests" / "data" / ds, sim, prefix="hidden_")
            hidden_truth[ds] = rec = truth_record(spec, sim)
        print(f"{name:18s} recorded={rec['n_recorded']:6d} unrecorded={rec['n_unrecorded']:5d} "
              f"rho={rec['spectral_radius']:.3f} rho_eff={rec['effective_spectral_radius']:.3f} "
              f"f={np.round(rec['evoked_fraction'], 3)}")
    if hidden_truth:
        (out_dir / "tests" / "data").mkdir(parents=True, exist_ok=True)
        with open(out_dir / "tests" / "data" / "ground_truth.json", "w", newline="\n") as fh:
            fh.write(json.dumps(hidden_truth, indent=1))
    if dev_truth_path:
        with open(dev_truth_path, "w", newline="\n") as fh:
            fh.write(json.dumps(dev_truth, indent=1))


if __name__ == "__main__":
    args = sys.argv[1:]
    dev = None; only = None; off = 0
    if "--dev-truth" in args:
        k = args.index("--dev-truth"); dev = args[k + 1]; del args[k:k + 2]
    if "--seed-offset" in args:
        k = args.index("--seed-offset"); off = int(args[k + 1]); del args[k:k + 2]
    if "--only" in args:
        k = args.index("--only"); only = args[k + 1:]; del args[k:]
    if len(args) != 1:
        sys.exit("usage: python generate_data.py <out_dir> [--dev-truth FILE] [--seed-offset K] [--only NAME ...]")
    main(args[0], dev, only, off)

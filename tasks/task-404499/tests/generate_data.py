"""Synthetic minute-bar generator for binned-error-cascades.

Generative model (per dataset, D = 3 services, 60 daily sessions of 390 one-minute bars):

  lambda_i(t) = 1{t in a session} * [ mu_i(t) + sum_j sum_{t_k^j < t} A[i, j] * g_j(t - t_k^j) ]

  * types 0, 1, 2 are the errors originated by three services of an online brokerage's order pipeline (order
      gateway, risk check, order router; the story is in instruction.md and README.md); an error makes clients
      retry automatically or re-submit by hand, and the retries fail again at the same or another service
  * g_j: delay density of an error of any service triggered by an error of service j, a truncated power law (Lomax)
      g_j(s) proportional to (1 + s / c_j)^(-(1 + gamma_j)) on 0 <= s <= 600 s (c_j = 1-4.5 s, gamma_j = 0.55-0.9):
      most triggered errors follow within seconds (automatic retries after timeouts, jittered back-off), i.e.
      inside the parent's minute or the next one, with a heavy tail out to 10 minutes (orders re-submitted by
      hand, connection re-establishment back-off)
  * sessions: day d starts at d * 86400 + 34200 s (09:30) and ends 23400 s later (16:00, the market session the
      pipeline serves); nothing happens outside sessions and nothing carries over to the next day (children born
      after the close are never born)
  * mu_i(t) = m[i] * s_i(tau) * L_i(t), tau = time since the open, with the daily profile
      s_i(tau) = (1 + depth_i x^2 + skew_i x) / (1 + depth_i / 3),  x = 2 tau / 23400 - 1
    (mean 1 over the session; identical every day and, within a dataset, the same for the three services: every
    order passes all three; depth 2.5-5, skew -0.5-0.3, negative skew = the open busier than the close, orders
    entered outside the session are rejected before the pipeline) and a hidden LEVEL L_i(t) = F_d * M(t) * U_i(t), three
    independent factors, each with mean 1:
      F_d   day factor, one lognormal draw per session shared by the three services (log-sd `day_sd`, 0.20-0.30):
            the day's order traffic;
      M(t)  shared traffic regime, a Markov jump process (fresh lognormal draw, log-sd `traffic_sd` 0.25-0.40, at
            the open and at Poisson times with mean spacing `traffic_dwell`, 30-80 min), shared by the services;
      U_i(t) health regime of service i, a Markov jump process of the same kind (log-sd `lev_sd` 0.50-0.70, mean
            spacing `dwell` 8-19 min), independent across services and days.
    Hence Cov(L_i(t), L_j(t + u)) = (1 + vF)(1 + vM rM(u))(1 + [i = j] vU rU(u)) - 1, with v = exp(sd^2) - 1 and
    r(u) = exp(-|u| / dwell).
  * m[i] is set from a target mean error rate lam[i] (errors per second, 4.8-8.4 per minute) by m = (I - A) lam,
      so that the stationary mean rate of service i is lam[i]
  * outages: runs of 10-40 whole minutes inside sessions (at least 5 minutes from the open and the close, at least
      3 minutes apart; 1.5-3 % of the minutes) in which the collector's storage backend (a single, unreplicated
      self-hosted metrics store) was down, independently of the services: the per-minute counts of those minutes were never stored; the services keep running and errors
      keep triggering errors, only the counts are lost
  * OBSERVATION: only the number of errors of each service in each recorded minute is released (bars.csv). Error
      times are never released.

Simulation uses the cluster (branching) representation, so every error carries a flag saying whether it is a
background (immigrant) or a triggered error. The ground-truth endogenous fraction is the realised share of triggered
errors among the errors of each service that fall in recorded minutes.

This file is the source of every expected value the verifier uses: tests/data/ground_truth.json (generating
branching matrix, its spectral radius and the realised endogenous fractions from the simulated parent labels) is
written by main() below, together with the hidden and development datasets. Nothing is fitted; the oracle plays no
part. With numpy 1.26.4 (the version in both images) a run reproduces every file byte for byte, because all
randomness comes from the fixed per-dataset seeds.

Usage:
  python generate_data.py <out_dir> [--dev-truth FILE]
      writes <out_dir>/environment/data/dataset_{1,2,3}/, <out_dir>/tests/data/hidden_{1..6}/ and
      <out_dir>/tests/data/ground_truth.json; --dev-truth also writes the development truth.
  Reproduce the shipped files (e.g. in the verifier image):
      python3 /tests/generate_data.py /tmp/regen && diff -r /tmp/regen/tests/data /tests/data
"""
import json
import sys
from pathlib import Path

import numpy as np

D = 3
N_DAYS = 60
DAY = 86400.0
OPEN = 34200.0
SESSION = 23400.0
BAR = 60.0
NBAR = int(SESSION / BAR)          # 390 bars per session
L_CUT = 600.0

# ----------------------------------------------------------------------------- parameter specs
# A[i][j]: expected number of service-i errors directly triggered by one service-j error.
# c, g: Lomax scale (s) and tail exponent of the delay density of each triggering service.
# lam: target mean error rate (errors per second); depth, skew: daily profile.
# day_sd: log-sd of the day factor; traffic_sd, traffic_dwell: log-sd and mean regime length (s) of the shared
# traffic regime; lev_sd, dwell: the same for each service's health regime; outage_frac: share of bars lost.
SPECS = {
    # development datasets (shipped to the agent, truth NOT shipped)
    "dev/dataset_1": dict(seed=4911, A=[[.35, .00, .05], [.30, .20, .00], [.00, .25, .30]], c=[2.5, 4, 3],
                          g=[.6, .55, .7], lam=[.10, .12, .09], depth=[4] * 3, skew=[-0.3] * 3,
                          day_sd=0.25, traffic_sd=0.30, traffic_dwell=2700,
                          lev_sd=.60, dwell=700, outage_frac=0.02),
    "dev/dataset_2": dict(seed=4912, A=[[.25, .00, .00], [.10, .40, .05], [.35, .05, .15]], c=[4, 1.5, 3],
                          g=[.55, .8, .6], lam=[.09, .13, .11], depth=[3] * 3, skew=[-0.5] * 3,
                          day_sd=0.30, traffic_sd=0.25, traffic_dwell=3600,
                          lev_sd=.55, dwell=900, outage_frac=0.025),
    "dev/dataset_3": dict(seed=4913, A=[[.45, .05, .05], [.05, .30, .05], [.05, .05, .40]], c=[3.5, 4.5, 2],
                          g=[.7, .6, .55], lam=[.12, .08, .10], depth=[5] * 3, skew=[0.2] * 3,
                          day_sd=0.20, traffic_sd=0.35, traffic_dwell=1800,
                          lev_sd=.70, dwell=540, outage_frac=0.015),
    # hidden datasets (graded)
    "hidden/dataset_1": dict(seed=4901, A=[[.40, .05, .00], [.40, .15, .00], [.00, .35, .12]], c=[1.2, 2, 1.5],
                             g=[.6, .75, .55], lam=[.11, .12, .09], depth=[4.5] * 3, skew=[-0.4] * 3,
                             day_sd=0.25, traffic_sd=0.30, traffic_dwell=2400,
                             lev_sd=.60, dwell=720, outage_frac=0.02),
    "hidden/dataset_2": dict(seed=4902, A=[[.10, .40, .00], [.00, .12, .40], [.40, .00, .08]], c=[1.5, 1, 2.5],
                             g=[.55, .8, .6], lam=[.10, .10, .10], depth=[3.5] * 3, skew=[0] * 3,
                             day_sd=0.30, traffic_sd=0.35, traffic_dwell=3000,
                             lev_sd=.55, dwell=600, outage_frac=0.025),
    "hidden/dataset_3": dict(seed=4903, A=[[.50, .05, .00], [.05, .35, .05], [.00, .05, .25]], c=[3, 4.5, 4],
                             g=[.6, .65, .85], lam=[.08, .10, .12], depth=[2.5] * 3, skew=[-0.2] * 3,
                             day_sd=0.20, traffic_sd=0.25, traffic_dwell=4800,
                             lev_sd=.65, dwell=1000, outage_frac=0.03),
    "hidden/dataset_4": dict(seed=4904, A=[[.20, .00, .00], [.35, .45, .00], [.30, .00, .15]], c=[1, 3, 2],
                             g=[.7, .55, .8], lam=[.09, .14, .10], depth=[5] * 3, skew=[-0.5] * 3,
                             day_sd=0.25, traffic_sd=0.40, traffic_dwell=2100,
                             lev_sd=.60, dwell=480, outage_frac=0.015),
    "hidden/dataset_5": dict(seed=4905, A=[[.50, .10, .00], [.35, .30, .00], [.00, .30, .25]], c=[3, 1.5, 4.5],
                             g=[.55, .6, .55], lam=[.11, .10, .09], depth=[3] * 3, skew=[0.3] * 3,
                             day_sd=0.30, traffic_sd=0.30, traffic_dwell=3600,
                             lev_sd=.70, dwell=1150, outage_frac=0.02),
    "hidden/dataset_6": dict(seed=4906, A=[[.10, .00, .25], [.05, .12, .00], [.00, .20, .06]], c=[2, 4, 1.2],
                             g=[.8, .85, .7], lam=[.13, .09, .11], depth=[4] * 3, skew=[-0.1] * 3,
                             day_sd=0.20, traffic_sd=0.30, traffic_dwell=2700,
                             lev_sd=.50, dwell=800, outage_frac=0.025),
}


def background_rates(spec):
    m = (np.eye(D) - np.asarray(spec["A"], float)) @ np.asarray(spec["lam"], float)
    assert (m > 0.02).all(), m
    return m


# ----------------------------------------------------------------------------- simulation
def shape(tau, depth, skew):
    x = 2.0 * tau / SESSION - 1.0
    return (1.0 + depth * x * x + skew * x) / (1.0 + depth / 3.0)


def lomax_draw(rng, c, g, n):
    """Delays from the Lomax density truncated to [0, L_CUT] (inverse CDF)."""
    z = 1.0 - (1.0 + L_CUT / c) ** (-g)
    return c * ((1.0 - rng.uniform(0.0, 1.0, n) * z) ** (-1.0 / g) - 1.0)


def _jump_path(rng, dwell, sd):
    """Markov jump path on [0, SESSION): switch times (Poisson, mean spacing dwell) and lognormal values (mean 1)."""
    sw = [0.0]
    while True:
        nxt = sw[-1] + rng.exponential(dwell)
        if nxt >= SESSION:
            break
        sw.append(nxt)
    sw = np.asarray(sw)
    return sw, np.exp(sd * rng.standard_normal(len(sw)) - 0.5 * sd * sd)


def _path_at(path, tau):
    sw, lv = path
    return lv[np.searchsorted(sw, tau, side="right") - 1]


def immigrants(rng, spec, m):
    """Background errors: rate m_i s_i(tau) L_i(t), L_i = day factor x shared traffic regime x service regime."""
    t_all, k_all = [], []
    n_regimes = 0
    for d in range(N_DAYS):
        t0 = d * DAY + OPEN
        sd = spec["day_sd"]
        day = float(np.exp(sd * rng.standard_normal() - 0.5 * sd * sd))
        traffic = _jump_path(rng, spec["traffic_dwell"], spec["traffic_sd"])
        for i in range(D):
            health = _jump_path(rng, spec["dwell"], spec["lev_sd"])
            n_regimes += len(health[0])
            peak = m[i] * day * traffic[1].max() * health[1].max() * max(
                shape(0.0, spec["depth"][i], spec["skew"][i]), shape(SESSION, spec["depth"][i], spec["skew"][i]), 1.0)
            n = rng.poisson(peak * SESSION)
            tau = rng.uniform(0.0, SESSION, n)
            rate = (m[i] * day * _path_at(traffic, tau) * _path_at(health, tau)
                    * shape(tau, spec["depth"][i], spec["skew"][i]))
            keep = rng.uniform(0.0, peak, n) < rate
            t_all.append(t0 + tau[keep]); k_all.append(np.full(keep.sum(), i))
    return np.concatenate(t_all), np.concatenate(k_all), n_regimes


def cascade(rng, spec, t_imm, k_imm):
    A = np.asarray(spec["A"], float)
    c = np.asarray(spec["c"], float); g = np.asarray(spec["g"], float)
    times, types, trig = [t_imm], [k_imm], [np.zeros(len(t_imm), bool)]
    pt, pk = t_imm, k_imm
    while len(pt):
        close = np.floor(pt / DAY) * DAY + OPEN + SESSION
        nt, nk = [], []
        for i in range(D):
            cnt = rng.poisson(A[i, pk])
            if cnt.sum() == 0:
                continue
            par_t = np.repeat(pt, cnt); par_k = np.repeat(pk, cnt); par_c = np.repeat(close, cnt)
            ct = par_t + lomax_draw(rng, c[par_k], g[par_k], len(par_t))
            ok = ct < par_c
            nt.append(ct[ok]); nk.append(np.full(ok.sum(), i))
        if not nt:
            break
        pt = np.concatenate(nt); pk = np.concatenate(nk)
        times.append(pt); types.append(pk); trig.append(np.ones(len(pt), bool))
    t = np.concatenate(times); k = np.concatenate(types); tr = np.concatenate(trig)
    o = np.lexsort((k, t))
    return t[o], k[o], tr[o]


def outages(rng, frac):
    """Recorded-bar mask: runs of 10-40 lost bars, >= 5 bars from the open / close and >= 3 bars apart."""
    mask = np.ones((N_DAYS, NBAR), bool)
    target = int(round(frac * N_DAYS * NBAR))
    lost = 0
    while lost < target:
        d = int(rng.integers(N_DAYS)); ln = int(rng.integers(10, 41))
        st = int(rng.integers(5, NBAR - ln - 5))
        lo, hi = max(0, st - 3), min(NBAR, st + ln + 3)
        if not mask[d, lo:hi].all():
            continue
        mask[d, st:st + ln] = False
        lost += ln
    return mask


def simulate(spec, rng):
    m = background_rates(spec)
    ti, ki, n_regimes = immigrants(rng, spec, m)
    t, k, tr = cascade(rng, spec, ti, ki)
    mask = outages(rng, spec["outage_frac"])
    sess = np.floor(t / DAY).astype(int)
    bar = np.clip(np.floor((t - sess * DAY - OPEN) / BAR).astype(int), 0, NBAR - 1)
    rec = mask[sess, bar]
    counts = np.zeros((N_DAYS, NBAR, D), np.int64)
    np.add.at(counts, (sess[rec], bar[rec], k[rec]), 1)
    return dict(counts=counts, mask=mask, k=k, trig=tr, rec=rec, m=m, n_regimes=n_regimes)


def kernel_mean_delay(c, g):
    s = np.linspace(0.0, L_CUT, 600001)
    w = (1.0 + s / c) ** (-(1.0 + g))
    return float((s * w).sum() / w.sum())


def kernel_same_minute_share(c, g):
    """Share of triggered errors in the parent's minute when the parent time is uniform in its minute."""
    s = np.linspace(0.0, L_CUT, 600001)
    w = (1.0 + s / c) ** (-(1.0 + g)); w /= w.sum()
    return float((w * np.clip(1.0 - s / BAR, 0.0, None)).sum())


def truth_record(spec, sim):
    A = np.asarray(spec["A"], float)
    rec, k, tr = sim["rec"], sim["k"], sim["trig"]
    f = [float(tr[rec & (k == i)].mean()) for i in range(D)]
    return {
        "branching_matrix": A.tolist(),
        "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(A)))),
        "endogenous_fraction": f,
        "kernel": {"family": "truncated Lomax on [0, 600] s", "c": spec["c"], "gamma": spec["g"],
                   "mean_delay_s": [kernel_mean_delay(c, g) for c, g in zip(spec["c"], spec["g"])],
                   "same_minute_share": [kernel_same_minute_share(c, g) for c, g in zip(spec["c"], spec["g"])]},
        "target_rate_per_s": spec["lam"], "baseline_mean_rate": sim["m"].tolist(),
        "shape_depth": spec["depth"], "shape_skew": spec["skew"],
        "level_process": "day factor x shared traffic regime x per-service health regime (Markov jumps, lognormal "
                         "values with mean 1)",
        "day_sd": spec["day_sd"], "traffic_sd": spec["traffic_sd"], "traffic_mean_dwell_s": spec["traffic_dwell"],
        "level_sd": spec["lev_sd"], "level_mean_dwell_s": spec["dwell"], "n_regimes": sim["n_regimes"],
        "n_recorded": int(rec.sum()), "n_recorded_by_type": np.bincount(k[rec], minlength=D).tolist(),
        "n_unrecorded": int((~rec).sum()), "n_recorded_bars": int(sim["mask"].sum()),
        "outage_frac": spec["outage_frac"], "seed": spec["seed"],
    }


def write_dataset(folder, sim, name="bars.csv"):
    folder.mkdir(parents=True, exist_ok=True)
    counts, mask = sim["counts"], sim["mask"]
    with open(folder / name, "w", newline="\n") as fh:
        fh.write("session,minute,count_0,count_1,count_2\n")
        for d in range(N_DAYS):
            for b in range(NBAR):
                if mask[d, b]:
                    c = counts[d, b]
                    fh.write(f"{d},{b},{c[0]},{c[1]},{c[2]}\n")


def main(task_dir, dev_truth_path=None):
    task_dir = Path(task_dir)
    hidden_truth, dev_truth = {}, {}
    for name, spec in SPECS.items():
        sim = simulate(spec, np.random.default_rng(spec["seed"]))
        kind, ds = name.split("/")
        if kind == "dev":
            write_dataset(task_dir / "environment" / "data" / ds, sim)
            dev_truth[ds] = truth_record(spec, sim)
        else:
            # hidden files get their own names: they are different data from the dev files
            ds = ds.replace("dataset_", "hidden_")
            write_dataset(task_dir / "tests" / "data" / ds, sim, name="hidden_bars.csv")
            hidden_truth[ds] = truth_record(spec, sim)
        rec = (dev_truth if kind == "dev" else hidden_truth)[ds]
        print(f"{name:18s} recorded={rec['n_recorded']:7d} unrecorded={rec['n_unrecorded']:6d} "
              f"bars={rec['n_recorded_bars']:6d} rho={rec['spectral_radius']:.3f} "
              f"f={np.round(rec['endogenous_fraction'], 3)}")
    with open(task_dir / "tests" / "data" / "ground_truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(hidden_truth, indent=1))
    if dev_truth_path:
        with open(dev_truth_path, "w", newline="\n") as fh:
            fh.write(json.dumps(dev_truth, indent=1))


if __name__ == "__main__":
    args = sys.argv[1:]
    dev = None
    if "--dev-truth" in args:
        k = args.index("--dev-truth"); dev = args[k + 1]; del args[k:k + 2]
    if len(args) != 1:
        sys.exit("usage: python generate_data.py <out_dir> [--dev-truth FILE]")
    main(args[0], dev)

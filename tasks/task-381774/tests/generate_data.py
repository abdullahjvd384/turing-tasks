"""Synthetic intraday price generator for rough-volatility-inference.

Forward model (per dataset; time unit = one trading day; the volatility clock runs in trading
time only, so the overnight period takes no time):

  Y_t   fractional Ornstein-Uhlenbeck:  dY = -kappa Y dt + eta dW^H   (stationary, mean 0)
  Z_t   smooth multi-week component, independent of Y: daily white-noise knots convolved with a
        Gaussian bump of width z_w days, Z(t) = a * sum_j e_j exp(-(t - j)^2 / (2 z_w^2)),
        scaled to stationary s.d. z_sd (infinitely differentiable paths; absent when z_sd = 0)
  X_t = Y_t + Z_t                                            log-volatility; its small-scale
        roughness is that of Y: E(X_t+d - X_t)^2 ~ c d^(2H) as d -> 0
  sigma(t) = sig0 * s(tau) * exp(X_t)                       spot volatility of the log price
  s(tau)^2 = (1 + depth x^2 + skew x) / (1 + depth/3),  x = 2 tau - 1,  tau = time of day in [0, 1)
           (intraday U/J-shaped variance profile, mean 1, identical every day)
  efficient log price within a day:  dP = sigma(t) dB_t + compound-Poisson jumps
      jumps: Poisson(lam_jump) per day at uniform times, sizes N(0, (c_jump * sig0)^2)
  overnight: the log price moves by N(0, (c_night * sig0)^2) between the close and next open
  observed price: exp(P + noise) rounded to the cent, recorded every minute 09:30..16:00
      (391 prices a day), noise iid N(0, omega_d^2) per observation within day d (market
      microstructure); the noise level changes from day to day: log(omega_d / omega) ~ U[-om_hw, om_hw]
      (bounded), rescaled so that E[omega_d^2] = omega^2

The fBm increments are exact (Davies-Harte circulant embedding) on the 1-minute grid; the OU
drift is applied by an exact-in-mean first-order recursion. A burn-in of min(4/kappa, 3000)
days is discarded so the process starts close to stationarity.

Ground truth: H (and, for information only, eta, kappa, z_sd, z_w) are the generating parameters.
Z is drawn from a child stream spawned from the dataset's seed sequence, so the other draws do
not change and with z_sd = 0 a dataset is identical to the version without the component.

Usage:
  python generate_data.py <task_dir>   # writes environment/data/dataset_*, tests/data/hidden_*
"""
import gzip
import io
import json
import sys
from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve, lfilter

N_DAYS = 3780          # fifteen years of trading days
N_MIN = 390            # one-minute returns per 6.5 h session
BURN_MAX = 3000

# H: Hurst exponent of the rough component Y; sd1: target s.d. of the lag-1 increment of the daily
# average of 2Y (sets eta); kappa: mean reversion of Y (1/day); z_sd, z_w: s.d. and kernel width
# (trading days) of the smooth component Z (z_sd = 0: no Z); sig0: daily volatility scale;
# omega: typical noise s.d.; om_hw: half-width of the day-to-day log-uniform noise level (0: constant);
# lam_jump: jumps per day; p0: starting price.
SPECS = {
    # development datasets (shipped to the agent, truth NOT shipped)
    "dev/dataset_1": dict(seed=21, H=0.10, sd1=0.30, kappa=0.003, z_sd=0.45, z_w=10.0, sig0=0.011, depth=4.0,
                          skew=0.3, omega=1.5e-4, om_hw=0.0, lam_jump=0.10, c_jump=0.6, c_night=0.4, p0=480.0),
    "dev/dataset_2": dict(seed=22, H=0.20, sd1=0.26, kappa=0.006, z_sd=0.0, z_w=10.0, sig0=0.009, depth=3.0,
                          skew=-0.4, omega=1.6e-4, om_hw=0.35, lam_jump=0.15, c_jump=0.5, c_night=0.5, p0=431.0),
    "dev/dataset_3": dict(seed=23, H=0.06, sd1=0.30, kappa=0.002, z_sd=0.35, z_w=15.0, sig0=0.012, depth=5.0,
                          skew=0.0, omega=2.0e-4, om_hw=0.0, lam_jump=0.05, c_jump=0.8, c_night=0.3, p0=520.0),
    # hidden grading datasets (verifier image only)
    "hidden/dataset_1": dict(seed=201, H=0.04, sd1=0.30, kappa=0.001, z_sd=0.50, z_w=8.0, sig0=0.010, depth=4.5,
                             skew=0.2, omega=1.5e-4, om_hw=0.0, lam_jump=0.10, c_jump=0.6, c_night=0.4, p0=540.0),
    "hidden/dataset_2": dict(seed=202, H=0.09, sd1=0.32, kappa=0.002, z_sd=0.45, z_w=12.0, sig0=0.012, depth=3.5,
                             skew=-0.3, omega=1.8e-4, om_hw=0.0, lam_jump=0.12, c_jump=0.6, c_night=0.5, p0=476.0),
    "hidden/dataset_3": dict(seed=203, H=0.12, sd1=0.28, kappa=0.003, z_sd=0.0, z_w=10.0, sig0=0.009, depth=5.0,
                             skew=0.5, omega=2.0e-4, om_hw=0.35, lam_jump=0.20, c_jump=0.5, c_night=0.3, p0=343.0),
    "hidden/dataset_4": dict(seed=204, H=0.18, sd1=0.27, kappa=0.004, z_sd=0.50, z_w=8.0, sig0=0.011, depth=4.0,
                             skew=0.0, omega=1.5e-4, om_hw=0.0, lam_jump=0.08, c_jump=0.7, c_night=0.4, p0=518.0),
    "hidden/dataset_5": dict(seed=205, H=0.22, sd1=0.25, kappa=0.006, z_sd=0.0, z_w=10.0, sig0=0.010, depth=3.0,
                             skew=-0.5, omega=1.7e-4, om_hw=0.35, lam_jump=0.10, c_jump=0.6, c_night=0.4, p0=460.0),
    "hidden/dataset_6": dict(seed=206, H=0.26, sd1=0.24, kappa=0.008, z_sd=0.0, z_w=10.0, sig0=0.012, depth=4.5,
                             skew=0.3, omega=1.6e-4, om_hw=0.35, lam_jump=0.10, c_jump=0.6, c_night=0.5, p0=595.0),
}


def fgn(n, H, rng):
    """n exact fractional Gaussian noise values (unit step) by circulant embedding."""
    k = np.arange(n + 1)
    g = 0.5 * ((k + 1.0) ** (2 * H) - 2 * k ** (2.0 * H) + np.abs(k - 1.0) ** (2 * H))
    c = np.concatenate([g, g[-2:0:-1]])
    lam = np.fft.fft(c).real
    lam[lam < 0] = 0.0
    m = len(c)
    w = rng.normal(size=m) + 1j * rng.normal(size=m)
    return np.fft.fft(np.sqrt(lam / m) * w).real[:n]


def phi1(H):
    """Var of the lag-1 increment of the daily average of a standard fBm."""
    p = 2 * H
    return (2 ** (p + 2) - 4) / ((p + 1) * (p + 2))


def eta_of(spec):
    return spec["sd1"] / (2 * np.sqrt(phi1(spec["H"])))


def season2(tau, depth, skew):
    x = 2 * tau - 1
    return (1 + depth * x * x + skew * x) / (1 + depth / 3)


def smooth_component(rng, n_days, sd, width):
    """Z on the one-minute grid: sum_j e_j phi((t - j) / width), phi Gaussian, knots at day starts,
    e_j iid N(0, 1); scaled by the exact stationary s.d. (sum_j phi^2 is constant in t to 1e-12
    for width >= 1 day). Returns zeros when sd == 0."""
    n = n_days * N_MIN
    if sd <= 0:
        return np.zeros(n)
    pad = int(np.ceil(5 * width))
    e = rng.normal(size=n_days + 2 * pad)
    spikes = np.zeros((n_days + 2 * pad) * N_MIN)
    spikes[::N_MIN] = e
    u = np.arange(-pad * N_MIN, pad * N_MIN + 1) / N_MIN       # kernel argument in days
    phi = np.exp(-0.5 * (u / width) ** 2)
    z = fftconvolve(spikes, phi, mode="same")[pad * N_MIN:(pad + n_days) * N_MIN]
    # minute centres: shift by half a minute is immaterial for a kernel this smooth
    var = np.sum(np.exp(-(np.arange(-pad, pad + 1) / width) ** 2))
    return z * sd / np.sqrt(var)


def simulate(spec, rng):
    H, kappa = spec["H"], spec["kappa"]
    eta = eta_of(spec)
    burn = min(int(4 / kappa), BURN_MAX)
    dt = 1.0 / N_MIN
    n = (N_DAYS + burn) * N_MIN
    dW = fgn(n, H, rng) * dt ** H
    X = lfilter([1.0], [1.0, -np.exp(-kappa * dt)], eta * dW)[burn * N_MIN:]
    # Z uses a child stream spawned from rng's seed sequence: the parent stream is untouched
    zrng = np.random.default_rng(rng.bit_generator.seed_seq.spawn(1)[0])
    X = X + smooth_component(zrng, N_DAYS, spec.get("z_sd", 0.0), spec.get("z_w", 10.0))
    n = N_DAYS * N_MIN
    tau = (np.arange(n) % N_MIN + 0.5) / N_MIN
    sig = spec["sig0"] * np.sqrt(season2(tau, spec["depth"], spec["skew"])) * np.exp(X)
    r = sig * np.sqrt(dt) * rng.normal(size=n)
    n_jumps = rng.poisson(spec["lam_jump"], N_DAYS)
    for d in np.nonzero(n_jumps)[0]:
        for _ in range(n_jumps[d]):
            r[d * N_MIN + rng.integers(N_MIN)] += rng.normal(0.0, spec["c_jump"] * spec["sig0"])
    intraday = np.concatenate([np.zeros((N_DAYS, 1)), np.cumsum(r.reshape(N_DAYS, N_MIN), axis=1)], axis=1)
    night = np.concatenate([[0.0], rng.normal(0.0, spec["c_night"] * spec["sig0"], N_DAYS - 1)])
    open_level = np.cumsum(night + np.concatenate([[0.0], intraday[:-1, -1]]))
    logp = np.log(spec["p0"]) + open_level[:, None] + intraday
    # microstructure noise: iid N(0, omega_d^2) within a day; the noise level omega_d changes from
    # day to day: log(omega_d / omega) is uniform on [-om_hw, om_hw] (bounded variation, a factor
    # e^(2 om_hw) between the quietest and the noisiest day), rescaled so that E[omega_d^2] = omega^2
    # (child stream: the other draws are unchanged)
    grng = np.random.default_rng(rng.bit_generator.seed_seq.spawn(1)[0])
    hw = spec.get("om_hw", 0.0)
    u = grng.uniform(-1.0, 1.0, size=N_DAYS)
    norm = np.sqrt(np.sinh(2 * hw) / (2 * hw)) if hw > 0 else 1.0
    om_d = spec["omega"] * np.exp(hw * u) / norm
    logp_obs = logp + om_d[:, None] * rng.normal(size=logp.shape)
    price = np.round(np.exp(logp_obs), 2)
    iv = (sig ** 2 * dt).reshape(N_DAYS, N_MIN).sum(axis=1)
    return dict(price=price, iv=iv, eta=eta, n_jump_days=int((n_jumps > 0).sum()), om_d=om_d)


def write_dataset(folder, price, prefix=""):
    folder.mkdir(parents=True, exist_ok=True)
    nd, nm = price.shape
    day = np.repeat(np.arange(nd), nm)
    minute = np.tile(np.arange(nm), nd)
    buf = io.StringIO()
    buf.write("day,minute,price\n")
    for d, m, p in zip(day, minute, price.ravel()):
        buf.write(f"{d},{m},{p:.2f}\n")
    # mtime=0 keeps the gzip bytes deterministic
    with open(folder / f"{prefix}prices.csv.gz", "wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as gz:
        gz.write(buf.getvalue().encode())


def truth_record(spec, sim):
    return {
        "hurst": spec["H"],
        "eta": float(sim["eta"]),
        "kappa": spec["kappa"],
        "z_sd": spec["z_sd"],
        "z_w": spec["z_w"],
        "noise_level_log_halfwidth": spec["om_hw"],
        "seed": spec["seed"],
        "params": {k: v for k, v in spec.items() if k not in ("seed",)},
        "n_days": N_DAYS,
        "n_jump_days": sim["n_jump_days"],
        "sd_log_iv": float(np.std(np.log(sim["iv"]))),
    }


def main(task_dir):
    task_dir = Path(task_dir)
    hidden_truth, dev_truth = {}, {}
    for name, spec in SPECS.items():
        sim = simulate(spec, np.random.default_rng(spec["seed"]))
        kind, ds = name.split("/")
        if kind == "dev":
            write_dataset(task_dir / "environment" / "data" / ds, sim["price"])
            dev_truth[ds] = truth_record(spec, sim)
            rec = dev_truth[ds]
        else:
            ds = ds.replace("dataset_", "hidden_")
            write_dataset(task_dir / "tests" / "data" / ds, sim["price"], prefix="hidden_")
            hidden_truth[ds] = truth_record(spec, sim)
            rec = hidden_truth[ds]
        print(f"{name:18s} H={spec['H']:.2f} eta={rec['eta']:.3f} kappa={spec['kappa']} "
              f"sd(log IV)={rec['sd_log_iv']:.2f} jump days={rec['n_jump_days']}", flush=True)
    (task_dir / "tests" / "data" / "ground_truth.json").write_text(json.dumps(hidden_truth, indent=1), encoding="utf-8")
    (Path(__file__).resolve().parent / "dev_truth.json").write_text(json.dumps(dev_truth, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[3] / "tasks" / "task-381774")

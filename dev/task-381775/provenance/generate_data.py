"""Synthetic delayed-entry cohorts for joint-model-association (TB-Science #381775).

Forward model (time t = years since diagnosis):

  biomarker   m_i(t) = b0 + b1 t + b2 Z_i + u0_i + u1_i t,   (u0_i, u1_i) ~ N(0, D)
  measured    y_ij  = m_i(t_ij) + eps_ij,                     eps ~ iid N(0, s^2)
  hazard      h_i(t) = lam k t^(k-1) exp(gam Z_i + alpha m_i(t))       (Weibull baseline)
  entry       e_i ~ U(0, emax), independent of everything; patient enrolled only if T_i > e_i
  follow-up   C_i = e_i + min(fu, Exp(drop))  (administrative end + random drop-out)
  visits      at e_i + j (j = 0, 1, ...) jittered by U(-jit, jit), each after the first missed with
              probability miss, until min(T_i, C_i)

Event times are exact: with u = t^k the cumulative hazard is
  H(t) = lam exp(gam Z + alpha a) * int_0^{t^k} exp(alpha c u^(1/k)) du,   a = intercept, c = slope,
whose integrand is smooth in u even for k < 1. It is tabulated on a fine grid and inverted.

lam is set from h0 = lam * exp(alpha * b0) (the hazard scale of a typical patient), so that the event
fraction stays in a realistic range whatever alpha is.

Ground truth: alpha, b1 (slope) and gam (treatment) are the generating parameters.

usage: python generate_data.py <repo_root>
  writes tasks/task-381775/environment/data/cohort_{1,2,3}/   (dev, shipped)
         tasks/task-381775/tests/data/hidden_{1..6}/           (hidden, verifier only)
         tasks/task-381775/tests/data/ground_truth.json
         dev/task-381775/provenance/dev_truth.json
"""
import json
import sys
from pathlib import Path

import numpy as np

COMMON = dict(b0=2.0, b2=-0.5, sd0=1.0, gap=1.0, jit=0.1, miss=0.15, fu=7.0, drop=0.05)

SPECS = {
    # development cohorts (shipped to the agent, truth NOT shipped)
    "dev/cohort_1": dict(seed=51, N=1600, alpha=0.90, b1=0.30, sd1=0.50, rho=0.2, s=1.2, h0=0.07, k=1.2, gam=0.3, emax=4.0),
    "dev/cohort_2": dict(seed=52, N=1600, alpha=0.60, b1=0.20, sd1=0.40, rho=-0.1, s=1.0, h0=0.07, k=0.9, gam=-0.4, emax=3.0),
    "dev/cohort_3": dict(seed=53, N=1600, alpha=1.10, b1=0.45, sd1=0.60, rho=0.3, s=1.5, h0=0.06, k=1.5, gam=0.5, emax=5.0),
    # hidden grading cohorts (verifier image only)
    "hidden/cohort_1": dict(seed=501, N=1600, alpha=0.50, b1=0.25, sd1=0.45, rho=0.1, s=1.3, h0=0.08, k=1.0, gam=0.2, emax=3.5),
    "hidden/cohort_2": dict(seed=502, N=1600, alpha=0.80, b1=0.35, sd1=0.50, rho=0.2, s=1.2, h0=0.07, k=1.3, gam=-0.3, emax=4.0),
    "hidden/cohort_3": dict(seed=503, N=1600, alpha=1.00, b1=0.15, sd1=0.35, rho=-0.2, s=1.0, h0=0.07, k=0.8, gam=0.4, emax=4.5),
    "hidden/cohort_4": dict(seed=504, N=1600, alpha=1.20, b1=0.40, sd1=0.55, rho=0.3, s=1.4, h0=0.05, k=1.6, gam=0.0, emax=3.0),
    "hidden/cohort_5": dict(seed=505, N=1600, alpha=0.70, b1=0.50, sd1=0.60, rho=0.0, s=1.5, h0=0.06, k=1.1, gam=-0.5, emax=5.0),
    "hidden/cohort_6": dict(seed=506, N=1600, alpha=0.95, b1=0.30, sd1=0.45, rho=0.15, s=0.9, h0=0.07, k=1.4, gam=0.3, emax=2.5),
}

N_GRID = 4000


def params(spec):
    p = dict(COMMON)
    p.update(spec)
    p["lam"] = p["h0"] * np.exp(-p["alpha"] * p["b0"])
    return p


def event_time(p, z, a, c, rng, t_max):
    """Exact draw of T from the hazard lam k t^(k-1) exp(gam z + alpha (a + c t)); inf if T > t_max."""
    k = p["k"]
    u = np.linspace(0.0, t_max ** k, N_GRID + 1)
    g = np.exp(p["alpha"] * c * u ** (1.0 / k))
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (g[1:] + g[:-1]) * np.diff(u))])
    target = rng.exponential() / (p["lam"] * np.exp(p["gam"] * z + p["alpha"] * a))
    if target >= cum[-1]:
        return np.inf
    uu = np.interp(target, cum, u)
    return uu ** (1.0 / k)


def simulate(spec, rng):
    p = params(spec)
    cov = p["rho"] * p["sd0"] * p["sd1"]
    D = np.array([[p["sd0"] ** 2, cov], [cov, p["sd1"] ** 2]])
    t_max = p["emax"] + p["fu"] + 1.0
    pats, meas = [], []
    n_screened = 0
    while len(pats) < p["N"]:
        n_screened += 1
        z = int(rng.integers(0, 2))
        u0, u1 = rng.multivariate_normal([0.0, 0.0], D)
        a = p["b0"] + p["b2"] * z + u0
        c = p["b1"] + u1
        T = event_time(p, z, a, c, rng, t_max)
        e = rng.uniform(0.0, p["emax"])
        if T <= e:
            continue                                   # event before entry: never enrolled
        C = e + min(p["fu"], rng.exponential(1.0 / p["drop"]))
        obs, d = (T, 1) if T <= C else (C, 0)
        pid = len(pats) + 1
        pats.append((pid, z, e, obs, d))
        j = 0
        while True:
            tv = e if j == 0 else e + j * p["gap"] + rng.uniform(-p["jit"], p["jit"])
            if tv >= obs:
                break
            if j == 0 or rng.uniform() >= p["miss"]:
                meas.append((pid, tv, a + c * tv + p["s"] * rng.normal()))
            j += 1
    return dict(patients=pats, measurements=meas, n_screened=n_screened, p=p)


def write_cohort(folder, sim, prefix=""):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{prefix}patients.csv", "w", newline="\n", encoding="utf-8") as fh:
        fh.write("id,treatment,entry,time,event\n")
        for pid, z, e, obs, d in sim["patients"]:
            fh.write(f"{pid},{z},{e:.4f},{obs:.4f},{d}\n")
    with open(folder / f"{prefix}measurements.csv", "w", newline="\n", encoding="utf-8") as fh:
        fh.write("id,time,value\n")
        for pid, tv, y in sim["measurements"]:
            fh.write(f"{pid},{tv:.4f},{y:.4f}\n")


def truth_record(sim):
    p = sim["p"]
    pats = np.array(sim["patients"], float)
    return {
        "alpha": p["alpha"], "slope": p["b1"], "treatment": p["gam"],
        "params": {k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in p.items()},
        "n_patients": int(len(pats)), "n_events": int(pats[:, 4].sum()),
        "n_measurements": len(sim["measurements"]), "n_screened": sim["n_screened"],
    }


def main(root):
    root = Path(root)
    task = root / "tasks" / "task-381775"
    dev = root / "dev" / "task-381775"
    hidden_truth, dev_truth = {}, {}
    for name, spec in SPECS.items():
        sim = simulate(spec, np.random.default_rng(spec["seed"]))
        kind, ds = name.split("/")
        if kind == "dev":
            write_cohort(task / "environment" / "data" / ds, sim)
            rec = dev_truth[ds] = truth_record(sim)
        else:
            ds = ds.replace("cohort_", "hidden_")
            write_cohort(task / "tests" / "data" / ds, sim, prefix="hidden_")
            rec = hidden_truth[ds] = truth_record(sim)
        print(f"{name:16s} alpha={rec['alpha']:.2f} slope={rec['slope']:.2f} gam={rec['treatment']:+.2f} "
              f"patients={rec['n_patients']} events={rec['n_events']} ({rec['n_events'] / rec['n_patients']:.0%}) "
              f"meas={rec['n_measurements']} screened={rec['n_screened']}", flush=True)
    (task / "tests" / "data" / "ground_truth.json").write_text(json.dumps(hidden_truth, indent=1), encoding="utf-8")
    (dev / "provenance" / "dev_truth.json").write_text(json.dumps(dev_truth, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[3])

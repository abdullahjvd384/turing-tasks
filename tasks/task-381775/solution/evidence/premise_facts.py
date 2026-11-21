"""Generated ranges behind the README's physical-premise table, computed from the generator itself.
usage: python premise_facts.py GENERATOR.py > premise_facts.txt

For every hidden specification the generator is re-run with its own seed (simulate() returns the true times, the
recorded times, the types and the causes; the recorded events are byte-identical to the shipped files) and the
kernel quantiles are computed exactly from (c_j, gamma_j)."""
import importlib.util
import json
import sys

import numpy as np

spec_ = importlib.util.spec_from_file_location("gen", sys.argv[1])
gen = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(gen)
DAYS = gen.N_EPOCHS * gen.EPOCH_DAYS


def kernel_cdf(c, g, s):
    """Truncated Lomax CDF on [0, 600] s."""
    F = lambda x: 1.0 - (1.0 + x / c) ** (-g)
    return F(np.minimum(s, gen.L_CUT)) / F(gen.L_CUT)


def kernel_q(c, g, q):
    s = np.linspace(0, gen.L_CUT, 600001)
    return float(s[np.searchsorted(kernel_cdf(c, g, s), q)])


def logou_worst_corr(sd, tau, u, dt=10.0):
    """Smallest corr(X(t), X(t + u)) over the position of t in the 10-s grid (piecewise-constant exp-OU factor)."""
    m = np.ceil(u / dt)                               # worst alignment: the most grid steps apart
    return (np.exp(sd * sd * np.exp(-m * dt / tau)) - 1.0) / (np.exp(sd * sd) - 1.0)


def factor_corr(f, u):
    """corr(X(t), X(t + u)) of one factor (worst grid alignment for log-OU). Jump: P(no jump in u) = exp(-u/tau);
    semi-Markov (gamma(3) regimes of mean tau, stationary): P(no switch in u) = (1/tau) int_u^inf S(x) dx, computed
    numerically; a fresh independent value at every switch, so the correlation is that probability."""
    if f["form"] == "logou":
        return logou_worst_corr(f["sd"], f["tau"], u)
    if f["form"] == "jump":
        return np.exp(-u / f["tau"])
    from scipy.stats import gamma as G
    x = np.linspace(0.0, 20.0 * f["tau"], 400001); S = G.sf(x, 3.0, scale=f["tau"] / 3.0)
    tail = np.cumsum(S[::-1])[::-1] * (x[1] - x[0]) / f["tau"]
    return np.interp(u, x, tail)


def factor_ok(f):
    """Largest lag u >= 1 s at which corr(X(t), X(t + u)) < 1 - u/1200 (0 if none)."""
    u = np.arange(1.0, 7201.0)
    bad = u[factor_corr(f, u) < 1.0 - u / 1200.0 - 1e-12]
    return float(bad.max()) if len(bad) else 0.0


rows = []
for name, sp in gen.SPECS.items():
    if not name.startswith("hidden/"):
        continue
    t, r, k, c = gen.simulate(sp, sp["seed"])
    alerts = np.sort(r[k < 2])
    rec2 = np.sort(r[k == 2])
    # held records: inserted exactly 60 s after the last alert before them (millisecond rounding)
    p = np.searchsorted(alerts, rec2, side="left") - 1
    held = (p >= 0) & (np.abs(rec2 - alerts[np.maximum(p, 0)] - gen.Q_BUSY) < 2e-3)
    # hold periods: union of [a, a + 60) over the alerts, clipped to the epochs
    starts, ends = [], []
    for a in alerts:
        if ends and a <= ends[-1]:
            ends[-1] = a + gen.Q_BUSY
        else:
            starts.append(a); ends.append(a + gen.Q_BUSY)
    hl = np.asarray(ends) - np.asarray(starts)
    ep = gen.epochs()
    tot = sum(b - a for a, b in ep)
    cover = sum(min(e, b) - max(s, a) for s, e in zip(starts, ends) for a, b in ep if s < b and e > a)
    rng = np.random.default_rng(1)
    d0 = gen.draw_d0(rng, sp["audit"], 400000)
    long_ = d0[d0 > 2.0]
    kern = {f"g{j}": dict(median=round(kernel_q(sp["c"][j], sp["g"][j], 0.5), 1),
                          p90=round(kernel_q(sp["c"][j], sp["g"][j], 0.9), 1),
                          within5=round(float(kernel_cdf(sp["c"][j], sp["g"][j], 5.0)), 3),
                          beyond120=round(1.0 - float(kernel_cdf(sp["c"][j], sp["g"][j], 120.0)), 3))
            for j in range(3)}
    lev = sp["level"]
    sc, sd_ = lev["common"]["sd"], lev["idio"]["sd"]
    corr_ok = dict(common_shortfall_up_to_s=factor_ok(lev["common"]), type_shortfall_up_to_s=factor_ok(lev["idio"]))
    corr_ok["holds_for_all_u_ge_30"] = bool(max(corr_ok.values()) < 30.0)
    A = np.asarray(sp["A"])
    rows.append(dict(
        name=name,
        per_day=[round(float(np.sum(k == i)) / DAYS, 1) for i in range(3)],
        type1_share_of_alerts=round(float(np.mean(k[k < 2] == 1)), 3),
        exogenous_share_of_actions=round(float(np.mean(c[k == 2] == 0)), 3),
        kernels=kern,
        d_within2=round(float(np.mean(d0 <= 2.0)), 3), d_long_median=round(float(np.median(long_)), 1),
        d_long_p90=round(float(np.quantile(long_, 0.9)), 1), d_at_300=round(float(np.mean(d0 >= 299.999)), 4),
        held_time_share=round(cover / tot, 3), held_record_share=round(float(held.mean()), 3),
        hold_median=round(float(np.median(hl)), 1), hold_p99=round(float(np.quantile(hl, 0.99)), 1),
        hold_max=round(float(hl.max()), 1),
        amp=sp["amp"], peak_h=sp["peak"], level=lev,
        level_total_logsd=round(float(np.hypot(sc, sd_)), 3),
        level_cv=round(float(np.sqrt(np.exp(sc * sc + sd_ * sd_) - 1.0)), 3),
        cross_type_log_corr=round(sc * sc / (sc * sc + sd_ * sd_), 3),
        factor_corr_check=corr_ok,
        rho=round(float(max(abs(np.linalg.eigvals(A)))), 3), A02=A[0, 2], A20=A[2, 0], A01=A[0, 1],
        caused_fraction=[round(float(np.mean(c[k == i] == 1)), 3) for i in range(3)]))
for row in rows:
    print(json.dumps(row))


def rng_of(key, sub=None):
    v = [x[key] if sub is None else x[key][sub] for x in rows]
    return f"{min(v)}-{max(v)}"


print("ranges over the six hidden specifications:")
for i in range(3):
    print(f"  type {i} per day: " + "-".join(str(f(x["per_day"][i] for x in rows)) for f in (min, max)))
print("  type-1 share of alerts:", rng_of("type1_share_of_alerts"), " exogenous share of actions:",
      rng_of("exogenous_share_of_actions"))
for j in range(3):
    ks = [x["kernels"][f"g{j}"] for x in rows]
    print(f"  g{j}: median {min(q['median'] for q in ks)}-{max(q['median'] for q in ks)} s, 90th percentile "
          f"{min(q['p90'] for q in ks)}-{max(q['p90'] for q in ks)} s, within 5 s {min(q['within5'] for q in ks)}-"
          f"{max(q['within5'] for q in ks)}, beyond 120 s {min(q['beyond120'] for q in ks)}-"
          f"{max(q['beyond120'] for q in ks)}")
print("  D: within 2 s", rng_of("d_within2"), "; D > 2 s: median", rng_of("d_long_median"), "s, 90th percentile",
      rng_of("d_long_p90"), "s; at the 300-s timeout", rng_of("d_at_300"))
print("  writer holding (share of time)", rng_of("held_time_share"), "; records held", rng_of("held_record_share"),
      "; hold periods median", rng_of("hold_median"), "s, 99th percentile", rng_of("hold_p99"), "s, max",
      rng_of("hold_max"), "s")
print("  rho", rng_of("rho"), "; A[0][2]", rng_of("A02"), "; A[2][0]", rng_of("A20"), "; A[0][1]", rng_of("A01"))
for i in range(3):
    print(f"  caused fraction type {i}: " + "-".join(str(f(x["caused_fraction"][i] for x in rows)) for f in (min, max)))
print("  level: total log-sd", rng_of("level_total_logsd"), "; sd / mean of L_i", rng_of("level_cv"),
      "; correlation of the log levels of two types", rng_of("cross_type_log_corr"))
print("  common factor log-sd", "-".join(str(f(x["level"]["common"]["sd"] for x in rows)) for f in (min, max)),
      ", tau", "-".join(str(f(x["level"]["common"]["tau"] for x in rows)) for f in (min, max)), "s; type factor log-sd",
      "-".join(str(f(x["level"]["idio"]["sd"] for x in rows)) for f in (min, max)), ", tau",
      "-".join(str(f(x["level"]["idio"]["tau"] for x in rows)) for f in (min, max)), "s")
print("every factor of every specification (development included): corr(X(t), X(t+u)) >= 1 - u/1200 checked for "
      "u = 1..7200 s (log-OU at the worst 10-s grid alignment); largest lag with a shortfall:")
allok = True
for name, sp in gen.SPECS.items():
    for which in ("common", "idio"):
        f = sp["level"][which]
        b = factor_ok(f)
        allok &= b < 30.0
        print(f"  {name} {which} ({f['form']}, sd {f['sd']}, tau {f['tau']} s): {b:.0f} s")
print("  bound holds for every u >= 30 s in every factor:", allok)

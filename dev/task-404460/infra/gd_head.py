"""Synthetic trade records for hot-potato-reflexivity.

Generative model (per dataset: trades of three instruments k = 0, 1, 2 on one exchange that trades around the
clock, a continuous record of 30 days, trade times in seconds from 00:00 of the first day, millisecond
resolution):

  * Trading decisions. Every trade is executed as part of a decision; a decision's first trade is its
    PRIMARY trade. A decision is either exogenous or evoked by one earlier trade (its parent):
      - exogenous primary trades of instrument i: a Cox process with intensity
            L_i(t) * m_i * s_i(hour of day),   s_i(h) = 1 + amp_i * cos(2 pi (h - peak_i) / 24)
        (the time-of-day shape has mean 1 and is the same every day) times a hidden ACTIVITY LEVEL L_i(t),
        mean 1, exogenous, independent between instruments, the same law for the three instruments. Its form
        differs between datasets:
          jump        Markov jump: a fresh log-normal level at the times of a Poisson process (mean spacing tau)
          logou       exp of a stationary Ornstein-Uhlenbeck process (correlation time tau), exact on a 10-s grid
          semimarkov  semi-Markov: gamma(shape 3) regimes with mean tau, a fresh log-normal level per regime
        L_i(t) is log-normal with the same law at every t, and every form satisfies
        corr(L_i(t), L_i(t + u)) >= 1 - u / 1200 for all u >= 30 s (jump and semimarkov: corr = P(no switch in
        u) >= 1 - u / tau with tau >= 1500 for every u >= 0; logou: constant on a fixed 10-s grid, corr >=
        1 - s (u + 10) with s = kappa(sigma) / tau, kappa = sigma^2 e^{sigma^2} / (e^{sigma^2} - 1), which is
        >= 1 - u / 1200 from u = 25 s on the shipped sets). The level is simulated from three hours before the
        record so that it is stationary at time 0.
      - evoked decisions: every trade of instrument j (whatever its role, including the later trades of a
        burst) evokes Poisson(B[i, j]) decisions on instrument i, whose primary trades follow it at delays drawn
        from the truncated Lomax density
            g_j(s) proportional to (1 + s / c_j)^(-(1 + gamma_j)),  0 <= s <= 600 s,
        with 2 <= c_j <= 20 s and 0.4 <= gamma_j <= 0.9.
  * Bursts, with an INHERITED propensity. A decision is a BURST with probability
        pi0  if it is exogenous,
        piH  if it was evoked by a trade of a burst decision (the primary trade or a later trade of a burst),
        piS  if it was evoked by the trade of a single-trade decision;
    a burst's primary trade is followed by n >= 1 further trades at delays in [0.01, 2] s after it; the law of n
    (poisson: 1 + Poisson(nu); geom: geometric with mean nmean; fixed: uniform on 1..nmax), the instruments of
    these trades (row mix[i] of a mixing matrix, i the instrument of the primary trade, drawn independently of
    the delays) and the delay shape (exp, unif, beta) differ between datasets and are the same for every decision
    of a dataset. The later trades of a burst do not start bursts. (Delays are drawn before the times are rounded
    to the millisecond, so a recorded delay can differ from [0.01, 2] s by at most 1 ms.)
  * Cause inheritance: every trade of a decision has the decision's cause: ENDOGENOUS if the decision was evoked,
    exogenous otherwise. Trades after the end of the record are not recorded; no trade before time 0 exists.

Ground truth per dataset (nothing is fitted; the oracle plays no part):
  * decision_matrix B (the generating parameter): expected number of instrument-i decisions evoked by one
    instrument-j trade;
  * reflexivity_index R: the growth factor per generation of a cascade, lim_g (max_i E[Z_g^(i)])^(1/g), equal to
    the spectral radius of the next-generation mean matrix K over (instrument, burst status of the trade's
    decision) (next_generation below): a trade of instrument j in a decision of status s evokes B[k][j]
    decisions on k, each a burst with probability pi_s (contributing delta_ki + E[n] mix[k][i] trades on i of
    status burst) or a single trade (one trade on k of status single). E[Z_g^(i)] = 1^T K^g v_i with v_i the
    expected trades of an exogenous decision on i by type, so the limit is the spectral radius of K;
  * endogenous_fraction: the realised share of endogenous trades among the recorded trades of each instrument.
All randomness comes from fixed per-dataset seeds; with numpy 1.26.4 a run reproduces every file byte for byte.

Usage:
  python generate_data.py <out_dir> [--dev-truth FILE] [--only NAME --seed-offset K]
      writes <out_dir>/environment/data/dataset_{1,2,3}/, <out_dir>/tests/data/hidden_{1..6}/ and
      <out_dir>/tests/data/ground_truth.json; --dev-truth also writes the development truth;
      --only / --seed-offset write one specification with seed + 1000 K (calibration replicates).
"""
import json
import sys
from pathlib import Path

import numpy as np

D = 3
N_DAYS = 30
DAY = 86400.0
T_END = N_DAYS * DAY
L_CUT = 600.0
W_BURST = 2.0
BURST_MIN = 0.01
BURST_SPAN = W_BURST - BURST_MIN
BURN = 3 * 3600.0


def _mix(d):
    """Row-stochastic burst-instrument matrix with diagonal d."""
    o = (1.0 - d) / 2.0
    return [[d, o, o], [o, d, o], [o, o, d]]


# B: decision matrix (rows: instrument of the evoked decision, columns: instrument of the evoking trade); c, g:
# Lomax scale (s) and tail exponent per evoking instrument; m: exogenous base rate of decisions (per s); amp, peak:
# time-of-day shape; level: form, sd (log-sd of the level), tau (s); burst: pi = (pi0, piS, piH) and the burst law.
SPECS = {
    "dev/dataset_1": dict(seed=51, B=[[.13, .04, .00], [.04, .11, .03], [.00, .05, .12]], c=[4, 9, 6], g=[.5, .7, .6],
                          m=[.00208, .00195, .00208], amp=[.6, .4, .7], peak=[15, 16, 14],
                          level=dict(form="jump", sd=.6, tau=1800),
                          burst=dict(pi=[.10, .05, .80], law="poisson", nu=2.0, mix=_mix(.8), delay="exp", scale=.6)),
    "dev/dataset_2": dict(seed=52, B=[[.15, .03, .03], [.03, .13, .04], [.04, .03, .13]], c=[3, 7, 14], g=[.4, .6, .8],
                          m=[.00156, .00168, .00156], amp=[.5, .7, .4], peak=[16, 15, 17],
                          level=dict(form="logou", sd=.55, tau=2400),
                          burst=dict(pi=[.14, .07, .75], law="geom", nmean=3.0, mix=_mix(.7), delay="unif")),
    "dev/dataset_3": dict(seed=53, B=[[.10, .09, .00], [.03, .06, .03], [.07, .05, .11]], c=[5, 3.5, 11], g=[.6, .45, .75],
                          m=[.00187, .00198, .00176], amp=[.9, .9, .7], peak=[14, 15, 16],
                          level=dict(form="semimarkov", sd=.65, tau=2000),
                          burst=dict(pi=[.08, .04, .82], law="fixed", nmax=6, mix=_mix(.85), delay="beta", a=2.0, b=3.0)),
    "hidden/dataset_1": dict(seed=4601, B=[[.13, .03, .05], [.05, .12, .00], [.03, .08, .11]], c=[3, 6, 4], g=[.5, .7, .6],
                             m=[.00165, .00165, .00176], amp=[.7, .5, .8], peak=[15, 14, 16],
                             level=dict(form="jump", sd=.6, tau=2700),
                             burst=dict(pi=[.12, .06, .78], law="poisson", nu=2.0, mix=_mix(.75), delay="exp", scale=.5)),
    "hidden/dataset_2": dict(seed=4602, B=[[.17, .03, .00], [.03, .14, .03], [.00, .03, .15]], c=[2.5, 5, 12], g=[.42, .6, .85],
                             m=[.00162, .00176, .00162], amp=[.4, .6, .5], peak=[17, 16, 15],
                             level=dict(form="logou", sd=.65, tau=3000),
                             burst=dict(pi=[.15, .08, .72], law="geom", nmean=2.8, mix=_mix(.8), delay="unif")),
    "hidden/dataset_3": dict(seed=4603, B=[[.10, .06, .00], [.07, .11, .00], [.00, .00, .05]], c=[4, 3, 8], g=[.55, .45, .7],
                             m=[.0016, .0014, .0022], amp=[.9, .8, .6], peak=[14, 15, 13],
                             level=dict(form="semimarkov", sd=.6, tau=1600),
                             burst=dict(pi=[.07, .04, .85], law="fixed", nmax=8, mix=_mix(.6), delay="beta", a=3.0, b=2.0)),
    "hidden/dataset_4": dict(seed=4604, B=[[.12, .00, .04], [.04, .12, .00], [.00, .04, .14]], c=[5, 3, 7], g=[.6, .5, .7],
                             m=[.00218, .00207, .0023], amp=[.6, .6, .6], peak=[15, 15, 15],
                             level=dict(form="jump", sd=.55, tau=1500),
                             burst=dict(pi=[.12, .05, .80], law="poisson", nu=1.5, mix=_mix(.85), delay="exp", scale=.8)),
    "hidden/dataset_5": dict(seed=4605, B=[[.14, .05, .00], [.05, .11, .05], [.00, .06, .14]], c=[9, 2.5, 4], g=[.8, .45, .6],
                             m=[.00218, .00207, .00207], amp=[.3, .7, .9], peak=[12, 18, 15],
                             level=dict(form="logou", sd=.6, tau=2000),
                             burst=dict(pi=[.06, .03, .80], law="geom", nmean=3.2, mix=_mix(.6), delay="unif")),
    "hidden/dataset_6": dict(seed=4606, B=[[.03, .17, .00], [.00, .03, .17], [.17, .00, .03]], c=[2.2, 6, 16], g=[.45, .65, .88],
                             m=[.00147, .00147, .00147], amp=[.8, .8, .8], peak=[16, 16, 16],
                             level=dict(form="semimarkov", sd=.7, tau=3600),
                             burst=dict(pi=[.10, .06, .80], law="fixed", nmax=6, mix=_mix(.8), delay="exp", scale=.4)),
}



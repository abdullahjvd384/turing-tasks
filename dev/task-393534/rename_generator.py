"""One-off: re-tell generate_data.py as passive acoustic monitoring (names, docstring, file and key names only;
the simulation code and seeds are untouched). usage: python rename_generator.py"""
from pathlib import Path

p = Path(__file__).resolve().parents[2] / "tasks" / "task-393534" / "tests" / "generate_data.py"
s = p.read_text(encoding="utf-8")
doc_end = s.index("import json")
newdoc = '''"""Synthetic passive-acoustic-monitoring call records for vocal-response-cascades.

Generative model (per dataset, three calling species i = 0, 1, 2 at one autonomous recorder, a continuous
record of 30 days, call onset times in seconds from 00:00 of the first day, millisecond resolution):

  * Exogenous calls of species i (not evoked by an earlier call): a Cox process with intensity
        L_i(t) * m_i * s_i(hour of day),   s_i(h) = 1 + amp_i * cos(2 pi (h - peak_i) / 24)
    (the time-of-day shape has mean 1 and is the same every day) times a hidden ACTIVITY LEVEL L_i(t),
    mean 1, exogenous, independent between species. Its form differs between datasets:
      jump        Markov jump: a fresh log-normal level at the times of a Poisson process (mean spacing tau)
      logou       exp of a stationary Ornstein-Uhlenbeck process (correlation time tau), exact on a 10-s grid
      semimarkov  semi-Markov: gamma(shape 3) regimes with mean tau, a fresh log-normal level per regime
    Every form satisfies corr(L_i(t), L_i(t + u)) >= 1 - u / 1200 for all u >= 0 (jump and semimarkov:
    corr = P(no switch in u) >= 1 - u / tau with tau >= 1500; logou: corr is convex in u with slope
    kappa(sigma) / tau at 0, kappa = sigma^2 e^{sigma^2} / (e^{sigma^2} - 1), and tau >= 1200 kappa).
    The level is simulated from three hours before the record so that it is stationary at time 0.
  * Co-evoked calls: the stimulus behind every exogenous call (a passing predator, a sudden noise) evokes,
    with probability pcm, n >= 1 further calls at delays in [0.01, 2] s after the exogenous call; the law of
    n (poisson: 1 + Poisson(nu); geom: geometric with mean nmean; fixed: uniform on 1..nmax), the species of
    these calls (row cm_mix[i] of a mixing matrix) and the delay shape (exp, unif, beta) differ between
    datasets. Co-evoked calls are not responses to a call. (Delays are drawn before the times are rounded
    to the millisecond, so a recorded delay can differ from [0.01, 2] s by at most 1 ms.)
  * Vocal responses: every call (exogenous, co-evoked or itself a response) of species j evokes
    Poisson(A[i, j]) response calls of species i at delays drawn from the truncated Lomax density
        g_j(s) proportional to (1 + s / c_j)^(-(1 + gamma_j)),  0 <= s <= 600 s,
    with 2 <= c_j <= 20 s and 0.4 <= gamma_j <= 0.9. Calls after the end of the record are not recorded.
    No call before time 0 exists.

Simulation uses the cluster representation, so every call carries its cause. Ground truth per dataset:
the generating matrix A, its spectral radius, and the realised response fraction (share of response
calls among the recorded calls of each species). Nothing is fitted; the oracle plays no part.
All randomness comes from fixed per-dataset seeds; with numpy 1.26.4 a run reproduces every file byte
for byte.

Usage:
  python generate_data.py <out_dir> [--dev-truth FILE] [--only NAME] [--seed-offset K]
      writes <out_dir>/environment/data/dataset_{1,2,3}/, <out_dir>/tests/data/hidden_{1..6}/ and
      <out_dir>/tests/data/ground_truth.json; --dev-truth also writes the development truth;
      --only / --seed-offset write one specification with seed + 1000 K (calibration replicates).
"""
'''
s = newdoc + s[doc_end:]
rep = [
    ('    """Row-stochastic follower-region matrix with diagonal d."""',
     '    """Row-stochastic co-evoked-species matrix with diagonal d."""'),
    ("# A: propagation matrix (rows: caused region, columns: causing region); c, g: Lomax scale (s) and tail\n"
     "# exponent per causing region; m: weather-driven base rate (per s); amp, peak: time-of-day shape;\n"
     "# level: form, sd (log-sd of the level), tau (s); cm: common-mode law.",
     "# A: response matrix (rows: responding species, columns: evoking species); c, g: Lomax scale (s) and\n"
     "# tail exponent per evoking species; m: exogenous base rate (per s); amp, peak: time-of-day shape;\n"
     "# level: form, sd (log-sd of the level), tau (s); cm: co-evoked-call law."),
    ("    times, regions, cause = [], [], []          # cause: 0 weather-driven, 1 common-mode, 2 propagated",
     "    times, regions, cause = [], [], []          # cause: 0 exogenous, 1 co-evoked, 2 vocal response"),
    ('        "propagation_matrix": A.tolist(),', '        "response_matrix": A.tolist(),'),
    ('        "propagated_fraction": [', '        "response_fraction": ['),
    ('        "common_mode_share": [', '        "coevoked_share": ['),
    ('"n_trips": int(len(times)), "n_by_region": ', '"n_calls": int(len(times)), "n_by_species": '),
    ('"common_mode": spec["cm"]', '"coevoked": spec["cm"]'),
    ('f"{prefix}trips.csv"', 'f"{prefix}calls.csv"'),
    ('fh.write("time,region\\n")', 'fh.write("time,species\\n")'),
    ("trips={rec['n_trips']:6d}", "calls={rec['n_calls']:6d}"),
    ("f={np.round(rec['propagated_fraction'], 3)} cm={np.round(rec['common_mode_share'], 3)}",
     "f={np.round(rec['response_fraction'], 3)} co={np.round(rec['coevoked_share'], 3)}"),
]
for a, b in rep:
    assert a in s, a[:70]
    s = s.replace(a, b)
s = s.replace("regions", "species")
p.write_text(s, encoding="utf-8", newline="\n")
print("ok")

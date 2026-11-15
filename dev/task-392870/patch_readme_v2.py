"""One-off: README numbers and text for v2 (after-news boost; v2 data, calibration, controls, sensitivity)."""
from pathlib import Path

p = Path(__file__).resolve().parents[2] / "tasks" / "task-392870" / "README.md"
s = p.read_text(encoding="utf-8")


def rep(a, b):
    global s
    assert s.count(a) == 1, (a[:80], s.count(a))
    s = s.replace(a, b)


rep("""trades, and the share of each pair's trades that belongs to decisions driven by unrecorded news. Execution bursts
that inherit their decision's cause and a randomly varying base activity level (a common factor times a pair factor,
forms unstated) are part of the record; graded on hidden datasets.""",
    """trades, and the share of each pair's trades that belongs to decisions driven by unrecorded news. Execution bursts
that inherit their decision's cause, stronger reactions in the 600 s after each news event, and a randomly varying
base activity level (a common factor times a pair factor, forms unstated) are part of the record; graded on hidden
datasets.""")
rep("""   the stated common-factor level, exact; only the news layer is missing) reads 19 to 31 % of the trades as reactions. It overstates the spectral radius by
   +0.21 to +0.29 and the endogenous shares by +0.22 to +0.33, and fails every hidden file by 4.7 to 6.9 times a
   bound.""", """   the stated common-factor level, exact; only the news layer is missing) reads 15 to 28 % of the trades as
   reactions. It overstates the spectral radius by +0.24 to +0.41 and the endogenous shares by +0.19 to +0.31, and
   fails every hidden file by 3.0 to 4.4 times a bound.""")
rep("""   fitted exactly) misses the small events and the tails of the large ones. Its news fractions are off by up to 0.18,
   and it fails 5 of 6 files (2.0 to 3.9 times) and passes hidden_4 (0.85).""",
    """   fitted exactly) misses the small events and the tails of the large ones. Its news fractions are off by up to
   0.22, and it fails every file, by 1.06 to 2.4 times.""")
rep("""   Ignoring bursts (`noburst`) fails by 5.8 to 9.0 times and scoring legs as base flow (`noinherit`) by 2.9 to 4.9
   times. GPT-6's pooled level smoother (from #392739; no bursts, no news) fails by 7.3 to 10.1 times at both widths.
3. **Common-factor activity level (weaker crux).** The base rate is `C D_i` times a daily shape. Leaving the level
   out (`nolevel`, everything else exact) fails 5 of 6 files by 1.37 to 2.08 times and passes hidden_5 (0.82):
   reward 0, but this crux is the weaker one.""",
    """   Ignoring bursts (`noburst`) fails by 3.9 to 6.2 times and scoring legs as base flow (`noinherit`) by 2.2 to 3.5
   times. GPT-6's pooled level smoother (from #392739; no bursts, no news) fails by 4.8 to 7.0 times at both widths.
3. **Common-factor activity level (weaker crux).** The base rate is `C D_i` times a daily shape. Leaving the level
   out (`nolevel`, everything else exact) fails 5 of 6 files by 1.11 to 1.72 times and passes hidden_5 (0.59):
   reward 0, but this crux is the weaker one.

The after-news boost is part of the stated model for physical realism and is NOT claimed as a crux. The boost
`kappa` is weakly identified: a boosted reaction inside a news window and a late news-driven decision look alike, so
the reference underestimates it (0.16 to 0.53 against 0.20 to 0.80 on the hidden files). The news-blind model
(`noboost`, the reference with `kappa` fixed at 0) still scores 0, but it fails only 2 of 6 files (1.20 and 1.21).""")
rep("""- Making the sampler leave the cascade-rich local mode from a cold start (2 h).""",
    """- Making the sampler leave the cascade-rich local mode from a cold start, and the after-news windows that follow
  the latent event times (3 h).""")
rep("""**Expert time: about 22 hours**""", """**Expert time: about 23 hours**""")
rep("""600 s after a news event evokes with weight `1 + kappa` (`kappa` 0.20 to 0.80 by dataset, stated at most 1),""",
    """600 s after a news event evokes with weight `1 + kappa` (`kappa` 0.20 to 0.80 by dataset, stated at most 0.9),""")
rep("""| trades per pair per day | 333-475 (31,606-40,095 trades per file; development 30,143-36,794) |""",
    """| trades per pair per day | 345-454 in the hidden files (32,374-39,727 trades per file; development 32,345-41,701) |""")
rep("""| news share of trades | 0.19-0.31 per pair | minority of activity | assumption |""",
    """| news share of trades | 0.15-0.28 per pair (hidden) | minority of activity | assumption |
| after-news boost | `kappa` 0.20-0.80 (stated at most 0.9); 39-56 % of the trades lie in a 600-s after-news window | reactions are stronger while news is fresh | assumption (the window length and step shape; a smooth decay is a measured departure) |""")
rep("""| spectral radius of `A` | 0.28-0.49 |""", """| spectral radius of `A` | 0.24-0.46 (calm market; up to 1.8 times inside the after-news windows) |""")
rep("""  and approximate for the lognormal ones (hidden_1, 4, 6). The reference's worst ratios to the bounds are no larger
  on the lognormal files (0.34, 0.43, 0.44) than on the others (0.52, 0.48, 0.49).""",
    """  and approximate for the lognormal ones (hidden_1, 4, 6). The reference's worst ratios to the bounds show no
  systematic difference (lognormal files 0.31, 0.78, 0.71; the others 0.71, 0.61, 0.16).""")
rep("""- Births and deaths of news events inside the role sweep use the window flags of the start of the sweep (the flags
  are recomputed after it and after every event-time update).""",
    """- Births and deaths of news events inside the role sweep use the window flags of the start of the sweep (the flags
  are recomputed after it and after every event-time update).
- The weakly identified boost: `kappa` estimated 0.16-0.53 against 0.20-0.80 on the hidden files, so the calm-market
  matrix is too high. Its spectral radius is off by +0.002 to +0.068 (laptop fits on the hidden files); with the TRUE
  windows `kappa` overshoots instead (0.84 against 0.45 on a validation realisation), with errors of the same size.""")
rep("""All of these are inside the calibration (Tolerances). Runtime: 65 s for one fit alone on this laptop, 184-379 s
with eleven fits at once;""", """All of these are inside the calibration (Tolerances). Runtime: 170-347 s per file on this laptop with eleven fits
at once;""")
rep("""**Generation.** `tests/generate_data.py`, with seeds 921-923 (development) and 9201-9206 (hidden), pre-registered;
specifications validated on fresh realisations (seed offsets 50 and 51) before the shipped files were generated.""",
    """**Generation.** `tests/generate_data.py`, with seeds 931-933 (development) and 9311-9316 (hidden), pre-registered;
specifications validated on fresh realisations (seed offset 50) before the shipped files were generated.""")
rep("""- **Three pairs, 30 continuous days.** Decision-level `B` entries 0 to 0.24 (diagonal 0.07 to 0.24), base rates `m_i`""",
    """- **Three pairs, 30 continuous days.** Decision-level `B` entries 0 to 0.198 (diagonal 0.056 to 0.198), base rates `m_i`""")
rep("""- **Evocation:** every trade evokes `Poisson(B[i][j])` decisions at truncated-Lomax delays.""",
    """- **Evocation:** every trade evokes `Poisson(w B[i][j])` decisions at truncated-Lomax delays, `w = 1 + kappa`
  within 600 s after any news event and 1 otherwise (`kappa` 0.20 to 0.80).""")
rep("""event (size 5.6; 30-s bins from -2 to +12 min; A all trades, N news-driven, E endogenous):

```
A |.   @*-... .   .            | max 121
N |    @=-.                    | max 103, total 208
E |    +@::-. .   :            | max 31, total 89
```

The news jump is followed by a train of reactions; on the tape only `A` is visible. Reference against the truth on
the hidden files (worst absolute error per check, laptop fits): A 0.014-0.022, spectral radius -0.006 to +0.012,
endogenous 0.008-0.022, news 0.005-0.023. #393492's model (`nonews`) on the same files: A 0.100-0.164, spectral
radius +0.21 to +0.29, endogenous 0.22-0.33, news 0.21-0.31.""",
    """event (size 4.2; 30-s bins from -2 to +12 min; A all trades, N news-driven, E endogenous):

```
A |    @#:-=.  .  .  :.        | max 103
N |    @=::-                   | max 85, total 193
E |    =@-==:  : .:. +-..      | max 37, total 181
```

The news jump is followed by a train of reactions that are boosted for 600 s; on the tape only `A` is visible.
Reference against the truth on the hidden files (worst absolute error per check, laptop fits): A 0.011-0.050,
spectral radius +0.002 to +0.068, endogenous 0.009-0.043, news 0.014-0.071. The no-news model (`nonews`) on the same
files: A 0.11-0.20, spectral radius +0.24 to +0.41, endogenous 0.19-0.31, news 0.18-0.28.""")
rep("""The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only; 31,606 to 40,095 trades, 30""",
    """The verifier runs `/root/estimator/estimate.py` on six hidden datasets (root-only; 32,374 to 39,727 trades, 30""")
rep("""every matrix entry within `TOL_A = 0.045`; the spectral radius recomputed from the submitted matrix within
`TOL_RHO = 0.045`; every endogenous fraction within `TOL_F = 0.075`; every news fraction within `TOL_N = 0.045`""",
    """every matrix entry within `TOL_A = 0.070`; the spectral radius recomputed from the submitted matrix within
`TOL_RHO = 0.095`; every endogenous fraction within `TOL_F = 0.070`; every news fraction within `TOL_N = 0.090`""")
rep("""- A: worst 0.0345 (alt_ar), 1.25 x 0.0345 = 0.0431 -> 0.045.
- Spectral radius: worst 0.0353 (alt_ar), 1.25 x 0.0353 = 0.0441 -> 0.045.
- Endogenous fraction: worst 0.0580 (alt_ar, hidden_3), 1.25 x 0.0580 = 0.0725 -> 0.075.
- News fraction: worst 0.0335 (alt_mmpp, hidden_4), 1.25 x 0.0335 = 0.0418 -> 0.045.

The reference alone: worst 0.031 / 0.028 / 0.038 / 0.030. The rule and both alternatives were fixed before the
results; alt_ar was kept although it widens the endogenous tolerance (the reference and alt_mmpp alone would give
0.050).""", """- A: worst 0.0545 (alt_ar, hidden_6), 1.25 x 0.0545 = 0.0681 -> 0.070.
- Spectral radius: worst 0.0744 (alt_ar, hidden_4), 1.25 x 0.0744 = 0.0930 -> 0.095.
- Endogenous fraction: worst 0.0545 (alt_ar, hidden_4), 1.25 x 0.0545 = 0.0681 -> 0.070.
- News fraction: worst 0.0705 (the reference, hidden_4), 1.25 x 0.0705 = 0.0881 -> 0.090.

The reference alone: worst 0.050 / 0.068 / 0.043 / 0.071. The rule and both alternatives were fixed before the
results. The tolerances are wider than in the news-blind design because the boost is weakly identified (Reference
solution, approximations).""")
rep("""- linear evocation with the truncated power law (scale c_j from 2 to 20 s, exponent gamma_j from 0.4 to 0.9, zero beyond 600 s),
  the same for every trade;""", """- linear evocation with the truncated power law (scale c_j from 2 to 20 s, exponent gamma_j from 0.4 to 0.9, zero beyond 600 s),
  the same for every trade, times `1 + kappa` inside a 600-s after-news window (kappa at most 0.9);""")
rep("""- **edge_1:** the profile at the cap (exponential with mean 30 s), size variance 3, every `c_j = 2` s, gamma at both
  bounds, the least bursty law, the level at its spread bound;""", """- **edge_1:** the profile at the cap (exponential with mean 30 s), size variance 3, every `c_j = 2` s, gamma at both
  bounds, the least bursty law, the level at its spread bound, and the boost at its bound (`kappa = 0.9`);""")
rep("""  at the cap with 6 % beyond 600 s, 20 small events per day, legs at the end of the window.""",
    """  at the cap with 6 % beyond 600 s, 20 small events per day, legs at the end of the window, no boost
  (`kappa = 0`).""")
rep("""Results (`edge_stress.txt`, laptop fits): every correct method stays within every bound, at worst 0.77 of a bound
(the reference at most 0.033 on any check, alt_ar 0.031, alt_mmpp 0.035). `nonews` fails both sets, by A 0.06 to
0.13 and spectral radius +0.14 to +0.22.""", """Results (`edge_stress.txt`, laptop fits): EDGE_RESULT.""")
rep("""- a 2-10 s news latency: 0.39-0.72;
- 15 % sub-second machine responses above the cap: 0.32-0.40;
- a news rate following the daily cycle: 0.34-0.64;
- the common factor raised by 1 + 0.5 E for 30 min after each event: 0.74-1.12 (news fraction off by 0.050 on
  hidden_5).

News-sensitive reactivity is NOT negligible. With reactions 1.5 times stronger in the 600 s after news, which covers
about half of the trades, the reference reaches 1.4-1.9 times a bound. Against the effective matrix
`A (1 + 0.5 s)` it reaches 1.1-1.9 times, through the news and endogenous fractions: it explains part of the extra
reaction after news as news. That market is outside the stated class, whose reactions are news-blind by statement.""",
    """- a 2-10 s news latency: 0.27-0.43;
- 15 % sub-second machine responses above the cap: 0.39-0.86;
- a news rate following the daily cycle: 0.30-0.43;
- the common factor raised by 1 + 0.5 E for 30 min after each event: 0.28-0.48;
- an after-news boost that decays smoothly (`1 + kappa exp(-u / 600)`) instead of the stated 600-s step: 0.21-0.34.

Every departure stays inside the bounds. (In the first, news-blind design, reactions 1.5 times stronger after news
moved the reference to 1.1-1.9 times a bound; that is why the boost is now part of the stated model.)""")
p.write_text(s, encoding="utf-8", newline="\n")
print("ok")

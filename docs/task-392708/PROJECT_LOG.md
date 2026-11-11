# Task #392708 — PROJECT_LOG (third design under this id, started 2026-11-10)

Two earlier designs under this id were deleted (storage-selected-cascades, refused by Run Checks as a re-skin of
#393534, commit 8be90a1; the #381730-based probes, paused and deleted, commit 90d1e1d). Nothing of either is restored,
reused or adapted; this is a new task.

## 1. Brief (author, 2026-11-10)

Study #393492 (trade-burst-reflexivity) and build a new task of strongly similar mathematical structure with a
meaningful new mathematical challenge ("closely related variant"; #404460 was built from #393492 the same way and
was approved). Adversarial difficulty first; no model evaluations, no benchmark credits; do not touch unrelated work.
Pull the latest main first.

Session start: `git fetch`: local main = origin/main (90d1e1d), nothing to pull; the working tree holds other
sessions' uncommitted work (394683, 393445, 393448, shared tools), not touched. `make_upload.py --check all`:
394683 OK; REFUSED (other sessions' tasks, reported, not touched): 393492, 393534, 393540, 404404, 404444, 404460,
404488, 404499, 404510 (invariant ledger missing; runtime gate; parametrize; README plot; live alternatives). Two
verifier containers of another session were running, so at most two heavy local processes here.

## 2. What #393492 is (inspected: instruction, README, PROJECT_LOG, solution/estimate.py, tests/generate_data.py,
## test_state.py, task.toml, data)

Trades of three instruments over 30 days (28-43k trades). Every trade belongs to a decision (primary trade plus an
optional burst of later trades 0.01-2 s after it, any instrument); exogenous primaries are a Cox process (24-h shape x
hidden level of unstated form: jump / log-OU / semi-Markov); every trade evokes Poisson(B[i][j]) decisions at
truncated-Lomax delays (2 <= c <= 20 s, 0.4 <= gamma <= 0.9, support 600 s); all trades of a decision inherit its
cause. Scored: the trade-level matrix A = (I + M) B, its spectral radius, the realised endogenous fractions
(tolerances 0.050 / 0.040 / 0.050). Reference: stochastic EM over the latent role of every trade (exogenous primary,
follower of a primary within 2 s, evoked primary of a trade within 600 s; Janossy burst-size law), FFBS of the level
on a 41-point grid. Crux: bursts after EVERY decision with cause inheritance (plain, #393534's reference, mean-field,
no-inheritance, 2-s aggregation all fail); the level crux is the weaker one.

## 3. Idea (Phase 1)

Excluded (used in this family): bursts with cause inheritance (#393492), plans (#394683), heritable burstiness and
the generation growth factor (#404460), salience / dispersion / finite pools (#393474, #404404, #404488, #393445),
level-dependent excitation and co-evoked clusters (#404444), aggregation to bars (#404499), sampled logging
(#393540), unrecorded callers (#381774), silence / lockout (#392739, #393448), venue / poll / rounded times (#392869,
#393406, #393413), outages (#381730), shared level (#390027), counterfactual load (#392762), masked ETAS (#404510),
storage selection (old #392708). Argued and dropped here: a fast HFT-reaction component (another rearrangement of
the fast-cluster attribution of #393534 / #393492 / #404444), decision-level vs trade-level evocation without marks
(counting quantities stay nearly unbiased), common-shock news clusters (weakly identified, #393492 log), finite
reactive-trader pools (close to #404404 / #393448), cause-dependent burst laws (subset of #404460).

**Chosen: impact-weighted reflexivity (latent aggregation of an observed mark).** Each trade records its notional
value. A trade's reactivity is its marginal price impact within its decision under a concave impact law: with S the
value of the decision's earlier trades and v its own value, w = (S + v)^alpha - S^alpha, so a whole decision of
value Q evokes in proportion to Q^alpha (square-root-type impact of metaorders, Toth et al. 2011; volume-dependent
excitation, Rambaldi, Bacry and Lillo 2017). A trade of instrument j evokes Poisson(B[i][j] w) decisions on i.
Scored: B (reactions per unit impact), alpha (impact exponent), realised endogenous fractions. The mark that drives
reactivity is a sum over an unlabelled decision, so:
- per-trade marks (each trade's own value, the published volume-marked Hawkes default) over-weight later trades of
  bursts (concavity: (S + v)^alpha - S^alpha << v^alpha);
- an unmarked fit followed by a regression of attributed offspring on the marks is attenuated (parents assigned
  without the mark);
- merging trades within 2 s (Filimonov-Sornette) merges fast evocations into decisions (and their values);
- no marks at all: alpha = 0 and B is the impact-averaged per-trade rate.
Correct method: the latent decision structure of #393492 with the impact weight inside the E-step; reassigning a
trade changes the reactivity of every later trade of the decision it leaves and of the one it joins (non-local).

## 4. Kill-fast bench (`dev/task-392708/proto/`, 2026-11-10)

`gen.py` (three bench specs b1-b3, alpha 0.5 / 0.3 / 0.75, burst probability 0.45-0.6; decision-total cumulative
value), `ref.py` (stochastic EM with modes ref / pertrade / novol / twostage), `run_bench.sh` (two fits at a time),
`evalb.py`. 300 sweeps, 46-114 s per fit on this laptop. Worst |dB| / dalpha / worst |df|:

| method | b1 (alpha .50) | b2 (alpha .30) | b3 (alpha .75, 68k trades) |
|---|---|---|---|
| ref (impact weight in the E-step) | .024 / +.025 / .029 | .019 / -.044 / .007 | .014 / +.002 / .006 |
| pertrade (own value v^alpha, bursts + inheritance) | .136 / +.122 / .057 | .211 / -.011 / .081 | .053 / +.050 / .012 |
| twostage (unmarked fit, then alpha and B from its labels) | .090 / +.200 / .060 | .140 / +.395 / .080 | .005 / -.018 / .005 |
| novol (#393492's model, w = 1) | .147 / -.500 / .060 | .226 / -.300 / .080 | .086 / -.750 / .005 |

Verdict: GO, with a design consequence. Both marked shortcuts lose their bias as alpha -> 1 (at alpha = 1 the impact
is additive, per-trade marks are exact and an unmarked attribution is nearly right); on b3 the two-stage shortcut
passes. Hidden alpha therefore stays in the concave regime, 0.30-0.55 (single-trade and short-horizon impact
exponents 0.2-0.6: Lillo, Farmer and Mantegna 2003; Potters and Bouchaud 2003; square-root metaorder impact in
Bitcoin, Donier and Bonart 2015). The two-stage bias is upward, not the attenuation first expected: the unmarked
fit gives later trades as many children as primary trades, and the regression then flattens the impact law (alpha
towards 1).

## 5. Generator (`tasks/task-392708/tests/generate_data.py`, written fresh) and design checks (`dev/task-392708/design.py`)

Physics correction before any data: impact is per instrument, so S counts only the decision's earlier trades ON
THE SAME INSTRUMENT (a cross-instrument leg starts at zero impact on its own instrument). Variation of every
nuisance form (input-domain rule): value law lognormal / gamma / log-normal body with a 12 % Pareto tail (index
1.7); daily shape one or two harmonics (24 h + 12 h); burst-instrument matrix symmetric or asymmetric; burst count
law poisson / geom / fixed; delay law exp / unif / beta; level jump / logou / semimarkov. Design checks (Monte Carlo
of the decision law, stationary decision rates): every spec 32-43k expected trades, next-generation radius over
decisions 0.44-0.61, within-hour shape ratio <= 1.43, level CV <= 0.795, logou correlation bound from u >= 25 s.
Seeds pre-registered before any fit: dev 7101-7103, hidden 7201-7206.

### 5.1 Physical premise table (for the README; to be attacked by a read-only reviewer before data are generated)

| quantity | generated range | real-world range | source |
|---|---|---|---|
| venue, instruments | one 24/7 crypto venue, three thin USDT-quoted pairs | small-cap pairs trade hundreds to thousands of times a day | Makarov and Schoar 2020 (JFE 135) |
| trades per instrument per day | about 330-650 | thin altcoin pairs | as above |
| trade notional | median 0.5-1.2 thousand USDT; log-sd 0.8-1.0, gamma shape 0.9-1.5, 12 % Pareto tail of index 1.7 | heavy-tailed trade sizes, tail index about 1.5-2 | Gopikrishnan, Plerou, Gabaix and Stanley 2000 (PRE 62) |
| decisions executed as bursts | 40-65 %, 1-6 later trades (mean 1.5-3), within 0.01-2 s | child orders of execution algorithms, multi-level fills, cross-pair arbitrage legs | Lillo, Mike and Farmer 2005; Bouchaud, Farmer and Lillo 2009 |
| impact law within a decision | I(q) = q^alpha, alpha 0.30-0.55 (dev up to 0.60), per instrument | single-trade and short-horizon impact exponents 0.2-0.6; square-root metaorder impact in Bitcoin | Lillo, Farmer and Mantegna 2003 (Nature 421); Potters and Bouchaud 2003; Donier and Bonart 2015 |
| reactions per unit impact | linear in the price move (trigger levels spread over price) | volume-dependent excitation of trades | Rambaldi, Bacry and Lillo 2017 (Quant. Finance 17) |
| reaction delay | truncated power law, c 2.2-16 s, gamma 0.4-0.88, support 600 s | power-law Hawkes kernels of trades, seconds to minutes | Hardiman, Bercot and Bouchaud 2013; Bacry, Mastromatteo and Muzy 2015 |
| activity level | log-sd 0.55-0.7, persistence 25-60 min; daily cycle amplitude 0.3-0.6 plus a 12-h harmonic up to 0.15 | volatility / news regimes; time-zone pattern of 24/7 crypto trading | Eross, McGroarty, Urquhart and Wolfe 2019 (RIBAF 49) |

### 5.2 Physical-premise review (read-only subagent, strict check 10, 2026-11-10): FAIL, fixed before any data

Verdict FAIL on the new layer (the #393492 skeleton passed). Findings and fixes, all in the generator before the
shipped files were generated:
1. "impact weight = price move" false (no depth scale, unsigned): renamed "impact weight", units (thousand USDT)^alpha;
   same-side decisions stated; the per-trade branching ratio goes in the README.
2. Impact neither builds up across decisions nor decays within 2 s: story = each decision walks fresh depth, the
   books refill between decisions; both stated as idealisations (overlap of decisions measured for the README).
3. alpha cited to metaorder square-root law (minutes to days): now single-trade / short-horizon impact (Lillo,
   Farmer and Mantegna 2003; Potters and Bouchaud 2003); one range 0.30-0.60.
4. Three USDT pairs cannot form a triangular arbitrage: later trades on other pairs re-told as hedge legs; burst
   cross-instrument share lowered (mix diagonal 0.7-0.9).
5. Burst story: "an execution bot sending one decision as several marketable orders 0.01-2 s apart"; burst
   probability lowered to 0.35-0.55.
6. Values contradicted their own citation: log-sd raised to 1.2-1.4, gamma shape 1.3-2.0 (light-tailed nuisance
   form), Pareto tail only in the lnpareto form; 5-USDT minimum notional added (no sub-minimum trades).
7. Trade-rate row: measured range and daily notional, better citation (Brauneis et al. 2021).
8. hidden_6 ring (diagonal 0.04, pure cycle): replaced by a lead-lag from the most liquid instrument 0 to 1 and 2,
   diagonals >= 0.16.
9. hidden_3 instrument 2 nearly isolated (B[2][2] = 0.06): raised to 0.15 (self-reacting, uncoupled pair).
10. Kernel has no latency: stated in the premise table with the measured within-2-s, beyond-60/100-s shares and
    Hardiman's flatter tail exponent.
11. Docstring: stated class bounds marked as bounds; "price move" removed.
12. Daily amplitude capped at 0.5 (peak-to-trough <= 3:1).
Then all B scaled by 1.15 and base rates by 1.1 (design check: 30-40k trades, decision-level radius 0.43-0.55).

## 6. instruction.md: drafted by Claude (author's standing choice) — disclose every sentence

Written by Claude Code from scratch (not edited from #393492's text); the sentences on execution limits, sandbox,
packages, the pass/fail sentence (variant 13) and the closing line are the repository's mandated forms (CLAUDE.md),
as in every task of ours. Sentences, in order:
1. Title "Impact-Weighted Reflexivity of Crypto Trading".
2. Objective sentence (estimate B per unit impact weight, alpha, endogenous shares).
3. Data paragraph: paths; trades.csv columns time / instrument / value; record.csv; USDT-quoted pairs of one 24/7
   exchange; time in s since 00:00 of day 1, ms; value in thousands of USDT, 4 decimals; start 0, end 2592000;
   complete record, nothing before start.
4. Decision paragraph: one decision per trade, primary trade; exogenous or evoked by one earlier trade (parent);
   cause of all trades of a decision; bursts: later trades on the same side, any instrument, 0.01-2 s after the
   primary on true times, ms clause; count law one per dataset for every primary instrument, variance <= 10;
   instruments and delays independent given the count, instrument law may depend on the primary instrument, one
   delay law; laws may differ between datasets, independent of time, values, level, cause; decisions independent;
   later trades never followed by later trades of their own; nothing marked.
5. Value / impact paragraph: value >= 0.005 (5-USDT minimum), drawn independently of everything else from a law
   depending only on the instrument; impact weight formula (display math); weights of a decision on an instrument
   sum to Q^alpha; alpha unknown, one per dataset, 0.25 <= alpha <= 0.75.
6. Exogenous paragraph: intensity L_i(t) s_i(t); shape same every day, ratio <= 1.8 within any hour; level form
   unspecified; exogenous: no trade influences its path; three levels independent with the same law, independent
   of values and burst draws, stationary; SD <= 0.9 mean; corr >= 1 - u/1200 for u >= 30 s.
7. Evocation paragraph: linear Hawkes weighted by impact; every trade can be a parent; B[i][j] w g_j(t - t0);
   g_j by parent instrument, truncated power law on [0, 600] s, 2 <= c_j <= 20, 0.4 <= gamma_j <= 0.9; meaning
   of B[i][j] (impact weight 1, e.g. a single-trade decision of value 1); rows / columns.
8. Deliverable paragraph: /root/estimator/estimate.py, CLI, three keys and their shapes and ranges.
9. Additional-data paragraph (mandated form; counts filled from the shipped files).
10. Packages (mandated form). 11. Accuracy + variant-13 sentence. 12. Closing line.

## 7. Spec validation (one fresh realisation, seed + 1000, of every hidden spec; before the shipped files existed)

`dev/task-392708/evidence/jobs_val1.txt`, `run_queue.py`, `control_sem.py`; worst |dB| / dalpha / worst |df|:
reference .007-.018 / -.039..+.012 / .005-.014 on all six. Controls: pertrade B .065-.133; twostage alpha
-.050 (h1) and +.098..+.222 (h2-h6); aggregate2 alpha +.041..+.138, f .039-.074; novol B .097-.186.
**Re-specification (before any shipped file):** two-stage's exponent sits at 0.50-0.72 whatever the truth, so on
hidden_1 (alpha 0.55) it was within 0.050; hidden_1's alpha was set to 0.42 (all other parameters unchanged). The
h1 validation realisation was regenerated and refitted: reference .015 / -.004 / .010, twostage alpha +.062,
pertrade B .084. Old h1 fits kept in dev/task-392708/evidence/fits_old/. Then the shipped files were generated
from the pre-registered seeds (offset 0) and kept: dev 29,515-38,215 trades, hidden 31,104-37,488.

## 8. Fits on the shipped files, calibration, controls (2026-11-10 evening; 4-5 host workers at the author's request)

- Reference on the shipped hidden files: worst .026 / .025 / .029 (94-129 s per file on the laptop, 4 fits at once).
- Correct alternatives: first version too slow under load (alpha grid of 201 points evaluated every sweep;
  ar_level full 41 x 41 FFBS): changed to a 51-point grid, banded AR transitions (6 steps), 8 MMPP states,
  300 / 400 sweeps; old fits archived (fits_old/alt_v1). Final: ar_level .013-.023 B, mmpp .010-.027 B,
  alpha <= .012, f <= .031 (0.17-0.28 s per sweep idle).
- Tolerances (rule fixed beforehand, 26 fits): 0.035 / 0.050 / 0.040 (calibration_table.txt).
- Control margins (worst check / tolerance, control_margins.txt): pertrade 2.5-4.1, twostage 1.21-4.46,
  aggregate2 1.46-3.36, novol 3.1-5.35, plain 11-16, nolevel 1.05-2.56, smoother_s6 2.5-2.9, GPT-6 program 9-16;
  every control fails 6 of 6.
- **Finding: the hidden level is not a crux here.** A Gaussian smoother at 30 min inside the reference's burst and
  impact model passes every file (worst 0.88 of the tolerances). The README claims the level as a nuisance only,
  and smoother_s30 is not shipped as a negative control (CLAUDE.md: never ship a passing crux-free control).
- GPT-6's pooled smoother program (#393492's port, dev/task-392708/evidence/smoother_gpt.py) is run but NOT shipped
  (98 % identical to the copies in #393474 / #393492; similarity rule, as for #393445); its stored estimates are
  replayed as gpt_s3 / gpt_s15.
- Class edge (edge_specs.py): reference .019 / .013 / .014 and .011 / .008 / .011.

## 9. Final validation (final images, 2026-11-10 evening; two Docker streams with separate --cpuset-cpus)

- Verifier image rebuilt once after the tolerances were fixed and run_times.json (diagnostics only, from #394683's
  verifier) was ported; every result below is on that image (sha256 52f9899c...).
- Offline oracle (agent image, --network none, solve.sh): exit 0, 389 s, artifact sha256 = solution/estimate.py.
- Five verifier runs on that artifact: reward 1 each, 28/28, 337-396 s per run, 44-73 s per file, one distinct
  diagnostics.json (cfb900f2...). In-image errors .0275 / .0232 / .0292 (Linux numerics: another Monte Carlo path),
  below each tolerance / 1.25, so the calibration rule is unchanged (README says so; test_state.py not touched).
- Correct alternatives LIVE: independent (mmpp) reward 1, 79-104 s per file; ar_level reward 1, 88-99 s per file.
- 28 controls as expected (control_results.json): every negative / baseline / exploit / contract control 0, the
  three isolation probes 1.
- Probes: collect / bound / SIGTERM / SIGKILL leave reward.txt = 0; read-only deliverable PASS; regeneration
  byte-identical (ground_truth.json sha256 10ceb76c...); isolation ALL PASS incl. late_exit / late_disk.
- `make_upload.py --check 392708`: OK.
- Similarity (difflib, whole file) vs #393492 / #404460 / #394683: instruction 0.59-0.63, estimate.py 0.53-0.59,
  generator 0.60-0.64, README 0.45-0.54. The exogenous-level paragraph (0.83 vs #393492) was reworded with the same
  facts (0.58); instruction.md is in neither image.
- Instruction disclosure (section 6) still holds; paragraph 6 (exogenous decisions) was reworded as above, and the
  dataset sizes ("between 31,000 and 37,500 trades, at most 0.99 times ...") and tolerances (0.035 / 0.050 /
  0.040) were filled in.
- Not run (author's decision): blind / model trials. Not run (time): local Harbor runs, profile scans.

## 10. Pre-upload review (read-only subagent against REVIEW_CHECKS.md, 2026-11-10) and fixes

Fixed (instruction.md, README.md and shipped evidence only; none is in either image, so every Docker result holds):
1. Values "drawn, independently of everything else in the record" was false (a value drives its trade's
   reactions): now "independently of the trade's time, role and cause, of the activity levels, of the burst draws
   and of the values of all other trades" (README idealisation lines likewise).
2. "different decisions are mutually independent" false for evoked decisions: "the burst draws of different
   decisions are mutually independent".
3. "one unspecified law for every primary instrument" (two readings): "one unspecified law, the same for all three
   primary instruments".
4. Count-law class too loose for the reference's 15-trade cap: added "a decision has more than 15 later trades with
   probability at most 0.002" (generated at most 0.001).
5. Tie order and recorded values: "trades with the same recorded time are listed by instrument label, and the
   trades of one decision on one instrument in the order in which they occurred"; S and v are recorded values.
6. README no longer mentions the hidden_1 re-specification (development history stays in section 7).
7. control_sem.py and run_queue.py now shipped in solution/evidence; GPT-6's program named as #393492's unchanged
   smoother_gpt.py, not copied (similarity).
8. Numbers: bursts "1 or more later trades, mean 1.6-3.0" (not 1-6); value log-sd 0.8-1.4 (gamma sets 0.83-1.03);
   novol 3.1-5.4 everywhere; overlap of decisions, hedge-leg share and later-trade share now in facts.txt; the
   unsourced growth-factor figure removed.
9. The alternatives' independence stated precisely: different level model class, exponent search, sweeps and seed;
   they share the reference's role sampler and impact-weight conditional.
Accepted risks (author to weigh): the "independent" comparator is independent in the level model only (precedent
#393492 / #394683, whose comparators also share the label sweep); the stated alpha class reaches 0.75, where the
two-stage shortcut passed in the kill-fast bench (hidden alpha 0.30-0.50); tolerances 1.25 x the worst correct
error with one fresh realisation per specification; README longer than the 40-90-line budget; narrowest control
margins twostage hidden_1 1.21x and nolevel hidden_6 1.05x.

## 11. Auto Review 1 (Task Data Validation, 2026-11-10): FAIL 4.7 on Evaluation framing only; v1.0.1

Every dimension passed except instruction.md Evaluation framing: "instruction.md:27 'The task is solved only if the
deliverable meets every listed bound ...; meeting only some bounds does not satisfy the task.' frames the requirement
as a condition for solving the task" (the variant-13 sentence CLAUDE.md mandated; it had failed the same way on #393448).
Fix (Claude-written, for disclosure): the sentence replaced by the judge's own rewrite, "The deliverable must meet every
listed bound on each of the six additional datasets; meeting only some bounds is insufficient." (variant 15);
task.toml version 1.0.1. instruction.md is in neither image, so every Docker result holds unchanged.
Prevention: CLAUDE.md now mandates variant 15; make_upload.py accepts v15 and refuses v13 (ledger next to `v15`);
REVIEW_CHECKS A0 and LESSONS_LEARNED updated. Audit: 17 other folders carry v13 (381774, 381775, 392739, 392762,
392869, 393445, 393474, 393492, 393534, 393540, 394683, 404404, 404444, 404460, 404488, 404499, 404510) and the
registered platform copies of 393445 and 394683: reported to the author, not patched (other sessions' tasks).
Zip rebuilt (212 files); the v1.0.0 platform copy moved to dev/task-392708/superseded/platform_copy_v1.0.0_24d7b341.zip;
--mark-uploaded 392708 (sha256 4468f6d42a31); --check 392708: OK.

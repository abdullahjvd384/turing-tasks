# Task #404460 — PROJECT_LOG

## 1. Brief (2026-11-01)

Author's brief: study #393492 (trade-burst-reflexivity: three-instrument trade records, decisions executed as
unlabelled bursts after every primary trade with cause inheritance, hidden activity level of unstated form, truncated
power-law reaction kernel; scored on the trade-level branching matrix A = (I + M) B, its spectral radius and the
endogenous fractions) and build a new task of strongly similar mathematical structure with a meaningful new
challenge. No model evaluations, no benchmark credits. instruction.md: Claude drafts it (author's standing choice,
memory `claude-drafts-instructions`), every sentence listed for disclosure. The machine's four cores are busy with
the #404444 session; the author frees them on request.

Session start: `make_upload.py --check all` run. Other tasks' refusals (PLATFORM COPY AT RISK: 392708, 392739,
393448, 393474, 393492, 393534, 393540, mostly "per-run limits not enforced"; many older tasks REFUSED / ZIP STALE;
404444 in progress) belong to other sessions: reported to the author, not touched. No folder, log or git history
exists for #404460.

## 2. Idea (Phase 1)

Excluded (already used on this family): bursts with cause inheritance (#393492), storage selection (#392708),
unrecorded species (#381774), per-call salience (#393474), post-alarm silence (#392739), lockout dead time
(#393448), trading plans (#394683), level-modulated responsiveness (#404444); killed earlier: duty-cycled recording,
unlogged masking, Neyman-Scott centres, classifier confusion, duplicates, queue-observed Hawkes. Solved families
(memory `solved-crux-families`) excluded.

Candidates considered (argued, not built):
1. Size- or generation-dependent productivity (iid marks, information decay along chains): the counting estimator
   of a first moment stays unbiased for iid marks; generation decay is a special case of candidate 5 with a fully
   latent type (weaker identification).
2. Publication batching (reactions start at the feed's publication grid): a shift of at most one batch against
   c >= 2 s; first-order counts unchanged. Weak.
3. Coarse (1-s) timestamps with randomisation as the default: bias unclear, the stated kernel still separates bursts
   from evocations. Weak.
4. Inhibitory cross-effects: the endogenous fraction loses its meaning. Rejected.
5. **Heritable burstiness (chosen; "hot-potato" algorithmic cascades).** The probability that a decision is
   executed as a burst depends on what started it: pi_0 for exogenous decisions, pi_H if the parent trade belongs to
   a burst decision, pi_S if it belongs to a single-trade decision (algorithms react to algorithmic child-order
   bursts with bursts of their own: Kirilenko et al. 2017 "hot potato" volume). Scored: the decision-level matrix B
   (evoked decisions per trade), the realised endogenous fractions, and the **reflexivity index defined as the
   asymptotic growth factor per generation of a cascade**. The trap: the natural reflexivity (#393492's target,
   the spectral radius of the 3 x 3 trade-level matrix) is a trade-weighted average over decisions of both kinds,
   while the growth factor is the Perron root of the 6 x 6 next-generation matrix over (instrument, burst status):
   K[(i,H),(j,s)] = pi_s [(I + E[n] mix^T) B]_ij, K[(i,S),(j,s)] = (1 - pi_s) B_ij. With exogenous decisions rarely
   bursts (pi_0 0.06-0.15) and assortative burstiness (pi_S 0.03-0.08, pi_H 0.75-0.85), the trade-weighted radius
   is low by 0.12-0.25 (exact, `proto/gen.py --analytic`): 3-6x a fair tolerance, by construction. B and the
   fractions are counting quantities (any correct attribution gets them); they keep #393492's burst and cause
   crux in the score (a fit without bursts inflates B; burst trades scored exogenous bias f).
   Correct treatment: the latent decision structure of #393492 plus a heritable status, which makes the Gibbs
   update non-local (a trade becoming the first later trade of a single-trade primary turns that decision into a
   burst and changes the likelihood of the status of every decision it evoked), then the multitype branching
   identity for the growth factor.

## 3. Kill-fast bench (`dev/task-404460/proto/`, 2026-11-01)

`gen.py` (six bench specs b1-b6, seeds 11-16: three level forms, three burst laws as #393492, pi as above; 32-36k
trades), `ref.py` (#393492's SEM + heritable status; `--shared` = one burst probability), `v393492.py` (#393492's
estimate.py unchanged) via `run_v393492.py`, `evalb.py`, `run_jobs.sh`, `jobs_bench.txt` (12 fits). Smoke test (6
sweeps on b1): runs. Bench run 2026-11-01 17:22-17:35 (cores freed by the author; 4 workers, 120-190 s per fit).

Worst |error| per file (max|dB| / dR / max|df|); `rhoA` = the reference's own fit with #393492's reflexivity (the
spectral radius of the trade-weighted 3 x 3 trade-level matrix), from the same fit:

| method | b1 | b2 | b3 | b4 | b5 | b6 |
|---|---|---|---|---|---|---|
| reference | .009/+.008/.004 | .011/+.010/.010 | .005/+.015/.008 | .005/-.012/.014 | .007/-.012/.011 | .005/+.010/.001 |
| rhoA (dR only) | -.161 | -.120 | -.201 | -.165 | -.258 | -.142 |
| v393492 (#393492's reference) | .057/-.180/.023 | .031/-.148/.027 | .036/-.222/.026 | .042/-.168/.024 | .039/-.269/.013 | .022/-.177/.041 |

The reference's burst probabilities: pi_0 within 0.008, pi_S within 0.02, pi_H within 0.02 of the truth on every
file. #393492's reference also misreads B by 0.02-0.06 (its one burst probability misattributes evoked bursts).

## 4. Go/no-go (2026-11-01): GO

Information wall passed (reference within 0.015 on every check of six files); the new crux misses by 0.12-0.27 on
the reflexivity index on every file, by construction (the trade-weighted radius) and for #393492's whole method.
B and f keep #393492's burst crux in the score. The level crux stays as weak as in #393492 (to be measured).

## 5. Build (2026-11-01)

- `tests/generate_data.py`: 3 dev (seeds 51-53) + 6 hidden specifications (seeds 4601-4606, pre-registered before
  any fit on them), varied as #393492 (level forms jump / logou / semimarkov, burst laws poisson / geom / fixed,
  delay shapes exp / unif / beta) plus pi_0 0.06-0.15, pi_S 0.03-0.08, pi_H 0.72-0.85; hidden R 0.47-0.72, the
  trade-weighted radius 0.11-0.25 lower (exact); instrument 2 of hidden_3 has no cross-instrument entries in B (coupled
  to instruments 0 and 1 only through cross-instrument burst trades, so K stays irreducible; corrected after the
  pre-upload review, which found the first wording "isolated" false).
- `solution/estimate.py` = `proto/ref.py`. Correct alternatives (`solution/evidence/`): `mmpp_comparator.py`
  (12-state MMPP level by Baum-Welch AND R from the next-generation matrix counted on the sampled cascades, not the
  parametric identity), `ar_level_variant.py`, `exact_variant.py` (ported from #393492).
- Controls: `run_v393492.py` (#393492's estimate.py unchanged), `science_controls.py` (shared, plain, noinherit,
  aggregate2, nolevel, hourblocks, smoother_s3 / s15), rho_trade from the reference's diagnostics.
- Spec validation and calibration replicates: `dev/task-404460/evidence/jobs_val.txt` (reference k = 1, 2, 3 on
  every hidden spec; v393492 k = 1), then `jobs_alt_k1.txt` (the three alternatives, k = 1).

Spec validation (reference on fresh realisations k = 1, 2, 3 of every hidden specification, before the shipped files
were generated; `evidence/evalcal.py`): worst 0.0127 (B entry) / 0.0384 (R, hidden_2 k1) / 0.0250 (f, hidden_2 k1)
over 17 fits; R errors of both signs on every spec (hidden_2: +0.038, +0.002, +0.008), so no specification was
changed. #393492's reference on k = 1: R low by 0.094 (hidden_2) to 0.261 (hidden_5). Two fits failed at start with
`OSError: [Errno 9] Bad file descriptor` on trades.csv (OneDrive sync); re-queued; later queues use
`evidence/run_q.sh` (three attempts per fit). Shipped files then generated from the pre-registered seeds (offset 0)
and kept: dev 31,589-33,581 trades, hidden 30,666-34,688.

## 6. instruction.md: drafted by Claude (author's standing choice) — disclose every sentence

The whole of `tasks/task-404460/instruction.md` was written by Claude Code, following #393492's accepted
instruction (the paragraphs on the development data, files, exogenous decisions and level, the kernel, execution
limits, sandbox, packages, pass/fail sentence and closing line are #393492's wording with this task's names and
numbers). Sentences, in order:
1. Title "Trading Cascades with Inherited Execution Bursts".
2. Development data paragraph (#393492 wording).
3. File paragraph (#393492 wording): trades.csv, record.csv, start 0 / end 2592000, complete record.
4. Decisions and level paragraph (#393492 wording): primary trade, exogenous / evoked, parent; intensity
   L_i(t) s_i(t); shape max/min within an hour <= 1.8 (generated <= 1.703); level form unspecified, exogenous,
   instruments independent with the same law, same distribution at every t; SD <= 0.9 x mean (generated CV <=
   0.795); corr >= 1 - u/1200 for u >= 30 s.
5. NEW burst paragraph: a decision is a single trade or a burst (window 0.01-2 s on true times, ms clause);
   burst probability pi_0 (exogenous), pi_H (parent belongs to a burst), pi_S (parent is a single-trade decision);
   unknown, may differ between datasets; in every dataset pi_S < pi_0 < pi_H (stated as a fact: holds in every
   generated set, input-domain rule); given a burst, number of further trades >= 1 with variance <= 10 (generated
   <= 7.04); instruments and delays mutually independent given the number, instrument law may depend on the primary
   instrument, one delay law; laws may differ between datasets, same for every decision of a dataset; nothing else
   depends on time, level or other decisions; later trades do not start bursts; nothing marked.
6. Evocation paragraph (#393492 wording) + "and in the same way"; definition of B (decision level); cause
   inheritance sentence.
7. NEW cascade paragraph: generations; Z_g^(i); R = lim (max_i E[Z_g^(i)])^(1/g) (display math); R <= 0.75 in
   every dataset (generated <= 0.724).
8. Deliverable paragraph: three keys decision_matrix, reflexivity_index, endogenous_fraction.
9. Additional datasets: 30,000-35,000 trades (generated 30,666-34,688), at most 1.04 x the largest development
   dataset (34,688 / 33,581 = 1.033); limits, sandbox, reset, exit status, read-only (#393492 wording).
10. Packages (#393492 wording).
11. Accuracy paragraph with the tolerances (from calibration) and the variant-13 sentence; closing line.

## 7. Calibration, controls (2026-11-01, laptop fits)

- Tolerances (rule fixed before the results; 60 fits: reference k = 0-3, mmpp_comparator / ar_level_variant /
  exact_variant k = 0, 1): worst 0.0237 (B, ar_level k0 hidden_3) / 0.0484 (R, exact_variant k1 hidden_2; all four
  methods read +0.04 to +0.05 on that realisation) / 0.0331 (f, ar_level k1 hidden_2) -> TOL_B 0.030, TOL_R 0.065,
  TOL_F 0.045. Reference on the shipped files: 0.011 / 0.011 / 0.011; 108-152 s per file with four fits at once.
  Class edge (edge_specs.py, 4 fits): 0.017 / 0.042 / 0.018. Development files: 0.009 / 0.024 / 0.013.
- Margins (worst check / tolerance per hidden file, control_margins.txt; every control fails 6 of 6): rho_trade
  1.95-3.70 (R), v393492 2.20-3.69 (R), shared 2.95-5.22, plain 7.3-14.9, noinherit 3.1-6.1, aggregate2 2.2-4.6,
  nolevel 1.13-2.16, hourblocks 1.45-2.54, smoothers 7.6-15.2. Correct alternatives at most 0.79. OPEN RISKS: nolevel
  on hidden_1 (1.13) and rho_trade on hidden_2 (1.95) are the narrowest margins; the level crux is stronger than in
  #393492 (nolevel fails all six files here) but still the weakest.

## 8. Pre-upload review against REVIEW_CHECKS.md (2026-11-01, read-only subagent) and fixes

Verified by the reviewer: truth (6 x 6 matrix rebuilt from simulate(), equal to next_generation on all 9 specs;
power iteration of max_i 1^T K^g v_i converges to the stored R, including hidden_3), every stated fact, tolerances
equal in instruction / tests / README, contract, task.toml. Findings fixed:
1. README claimed instrument 2 of hidden_3 "isolated" and that the max over starting instruments matters: false
   (cross-instrument burst trades couple it; K irreducible). Reworded in README and section 5 above.
2. README "40 to 61 % of the trades are later trades of bursts": that range is the share of trades in burst
   decisions (primary trades included); now "belong to bursts".
3. README gamma range 0.42-0.88 -> 0.4-0.88 (dev_2); shape ratio "at most 1.70" -> 1.703.
4. control_sem.py comment wording.
Instruction edits (Claude-written, for disclosure): "if its parent is a single-trade decision" -> "if its parent is
the trade of a single-trade decision"; "Apart from the dependence on the parent stated above, ..." -> "Apart from the
burst probability's dependence on the parent, ..." (pointer-back phrase); "The later trades of a burst do not start
bursts of their own." -> "A later trade of a burst is not followed by further trades of its own; only a decision's
primary trade is." (the old sentence could be read as "decisions evoked by later trades are never bursts").
Accepted risk (not changed, as in accepted #393492): in every specification the burst-instrument law is a symmetric
mix (one diagonal d) and the daily shape a single 24-h cosine; the instruction leaves both forms open (the reference
fits a free 3 x 3 instrument matrix and a 24-bin profile). Varying them needs regeneration and recalibration.

## 9. Final validation (final version, real images) and delivery (2026-11-01)

- Docker (WSL ~/potato404460-final; streams A and B in parallel, the 2-GB VM, after the laptop fits ended):
  offline oracle (agent image, --network none, solve.sh) exit 0, 293 s, artifact sha256 = solution/estimate.py;
  five verifier runs on that artifact: reward 1 each, 28/28, 365-528 s per run, byte-identical diagnostics.json
  (sha256 a29092e1239ba8f2...); in-image errors at most 0.0113 / 0.0115 / 0.0101 (added to the calibration as
  refimage: 66 fits, tolerances unchanged). Stream B: all 32 controls as expected (control_results.json); fault probes
  (collection error, 20-s backstop, SIGTERM, SIGKILL) leave reward.txt = 0; isolation ALL PASS (incl. CPU, memory,
  disk limit paths); regeneration byte-identical including ground_truth.json (sha256 03ca666f5b28...).
- The Docker precheck reported free RAM 926 MB (< 1500) with Docker/WSL already up and no fits running (VS Code,
  Slack, idle Claude windows); `docker_wait.sh` answered at once, so the streams ran; no VM error occurred.
- Review fixes of section 8 touched only README.md, instruction.md, PROJECT_LOG.md and a comment in
  solution/evidence/control_sem.py (none is in either image), so every Docker result above holds for the final files.
- `make_upload.py --check 404460`: OK. Zip `uploads/task-404460.zip` (59 files, 1.48 MB), `--mark-not-uploaded`.
- Not run (author's decision): blind / model trials. Not run (time): local Harbor runs, profile scans.
- Regenerable data (dev/task-404460/val, shipped, edge, proto/data) are not committed: `tests/generate_data.py
  --only NAME --seed-offset K`, `tests/generate_data.py shipped` and `solution/evidence/edge_specs.py` rebuild them.

## 10. Author actions

1. Review instruction.md (drafted by Claude; every sentence in section 6, edits in section 8) and disclose it.
2. Upload `uploads/task-404460.zip`, then immediately `python tools/make_upload.py --mark-uploaded 404460`.
3. Open risks: no trials (pass5 robustness unproven); narrowest control margins nolevel 1.13x (hidden_1) and
   rho_trade 1.95x (hidden_2); burst-instrument law and daily shape have one form in every set (section 8).

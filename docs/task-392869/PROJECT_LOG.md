# Task #392869 — followon-print-reflexivity (PROJECT_LOG)

The slot's earlier task (#392869, deleted in commit 38b6914b with its folder, dev evidence and log) is not reused
(memory `task-id-reuse`: a new task under a cleared ID is expected). Nothing of it was read or restored.

## 1. Brief (2026-11-11)

Author's brief: study #393492 (trade-burst-reflexivity) and build a new task strongly similar in mathematical
structure with a meaningful new challenge, as #404460 was built (approved). Closely related variant. No model
evaluations, no benchmark credits. Pull main first; maximum parallelism; the author said all CPU cores are free and
stale jobs of other sessions may be cleared (none were running at session start: no python / harbor process; Docker
Desktop idle). instruction.md: Claude drafts it (memory `claude-drafts-instructions`), every sentence listed for
disclosure (section 6).

Session start: `git pull` (up to date, 38b6914b), `make_upload.py --check all` run. REFUSED / PLATFORM COPY AT RISK on
other tasks (package rule by the kernel, socket wording, code-span metacharacters, parametrize, atomic reward,
synthetic plot, live alternatives; 404444 is the only task passing every check) belong to other sessions: reported to
the author, not touched.

## 2. Ideas (Phase 1)

Excluded as already used in this family (memory `solved-crux-families`, sibling READMEs): bursts with cause
inheritance (#393492), heritable burst status / 6 x 6 Perron root (#404460), cause-dependent response (#382876),
split orders / plans (#394683), per-call salience dispersion = latent frailty (#393474, #404488; solved family),
listener pools (#404404), shared or factor levels (#390027, #404499, #393540, #392762), delayed recording (#381775),
unrecorded species (#381774), post-alarm silence (#392739), level-modulated response (#404444), lockout dead time,
binned counts, missed events (#404510); killed in #404460 / #382876: size / generation productivity, publication
batching, coarse timestamps, inhibition, cascade-size tails, multi-leg spreads.

Considered and rejected (argued, not built):
1. Common + idiosyncratic level confounding cross-excitation: covered by #404499 / #390027; the level crux was the
   weak one in every sibling (nolevel passes some files), and a smoother-width crux is weak (fifth family).
2. Overdispersed per-decision responsiveness with a cascade-tail target: a hidden decision-level mixing distribution
   is the solved NPMLE-frailty family.
3. Per-decision (not per-trade) response, response timed from the burst's last trade, size-dependent productivity:
   every first-moment target is unbiased under these (the trade-weighted counts reproduce the decision-level
   growth factor).
4. Heritable reaction speed (fast / slow kernels): a re-skin of #404460's heritable-type Perron root.
5. Random cross-venue timestamp latency: the #381775 delayed-recording family.
6. **Role-dependent response (CHOSEN).** A decision's primary (first) print of instrument j evokes Poisson(P[i][j])
   decisions on i, each follow-on print Poisson(F[i][j]), F <= P entrywise (the first print reveals the decision;
   its continuation is partly anticipated: the impact of the predictable part of order flow is smaller, Lillo and
   Farmer 2004, Farmer et al. 2006). Scored: P, F, the decision-level reflexivity R = rho(P + F C) (C = follow-on
   composition) and the endogenous fractions. Default attractor: one response matrix for every trade (#393492's whole
   model) converges to the trade-weighted average of P and F and misses both by construction (37-50 % of the trades
   are follow-ons, but they parent only 7-31 % of the evoked decisions). Long diagnostic: separating P from F needs
   the latent role of every parent trade, which is confounded with fast evocations (c >= 2 s puts 10-45 % of the
   evocation mass inside 2 s) and with the level; relabelling one trade between primary and follow-on changes the
   likelihood of every decision it evoked (non-local Gibbs factor). R is first-moment robust (the pooled model gets
   it within 0.02-0.07 by fitting), so the trap bites through the response matrices.

## 3. Kill-fast bench (`dev/task-392869/proto/`, 2026-11-11)

`gen.py` (four bench specs b1-b4 on #393492's model + role-dependent response, seeds 71-74, 23-37k trades), `ref.py`
(#393492's SEM + role-dependent response with the non-local role factor; `--pooled` = #393492's model, `--nolevel`,
`--followzero` = follow-on prints evoke nothing), 300 sweeps, 4 workers, 80-110 s per fit. Worst |error| per file
(P / F / R / f):

| method | b1 | b2 | b3 | b4 |
|---|---|---|---|---|
| reference, seed 0 | .013 / .016 / .002 / .009 | .009 / .020 / .005 / .012 | .012 / .015 / .006 / .008 | .038 / .024 / .012 / .017 |
| reference, seed 1 | .015 / .011 / .001 / .007 | | .010 / .014 / .009 / .009 | |
| pooled (#393492) | .133 / .107 / .044 / .052 | .144 / .176 / .043 / .048 | .101 / .079 / .025 / .039 | .096 / .134 / .020 / .022 |
| followzero | .083 / .090 / .016 / .021 | .051 / .100 / .018 / .024 | .099 / .100 / .017 / .014 | .102 / .120 / .020 / .028 |
| nolevel | .058 / .018 / .062 / .071 | .045 / .013 / .041 / .053 | .056 / .023 / .081 / .081 | .071 / .027 / .051 / .057 |

## 4. Go/no-go (2026-11-11): GO

Information wall passed (P within 0.038, F within 0.024, R within 0.012, f within 0.017 on four files); two seeds
agree within 0.005. The pooled model misses P by 0.10-0.14 and F by 0.08-0.18 on every file (2-5x any fair
tolerance), the follow-on-zero shortcut by 0.05-0.12; no level fails R / f by 0.04-0.08 (the level crux is stronger
here than in #393492 at the same level specifications).

## 5. Build (2026-11-11)

- `tests/generate_data.py` (new code on #393492's model): 3 development specs (seeds 91-93), 6 hidden (9101-9106),
  pre-registered before any fit on them; level forms jump / logou / semimarkov, burst laws poisson / geom / fixed,
  delay shapes exp / unif / beta. F / P diagonal 0.10-0.56 and 1.00 (instrument 2 of hidden_3), 7 entries with
  F = 0 < P (hidden_2: hedge legs evoke no cross reaction). Base rates rescaled once (before any fit) to 32.5-34.2k
  trades per file.
- Spec validation before any fit on the shipped files: reference and pooled on realisation k = 1 of every hidden
  spec (`dev/task-392869/main.log`, first 12 fits): reference worst 0.031 (P) / 0.022 (F) / 0.016 (R) / 0.018 (f),
  errors of both signs; pooled 3.1-5.0x the placeholder tolerances. No specification changed.
- Physical-premise review (read-only subagent, strict check 10) on the generator, the draft instruction and a draft
  premise table, after the shipped seeds were generated and before any result on them was read: FAIL on wording only,
  no data change required. Fixed in the README (data unchanged): the burst story no longer says "fills of one order
  sweeping the book" (those share one timestamp) but child-order runs (Hasbrouck and Saar 2013) and hedge legs
  (assumption); Chakravarty et al. 2012 dropped; the role split justified by a binary mechanism (the first print
  moves the price, follow-on prints trade at the moved price; non-price-changing trades excite less, Bacry, Jaisson
  and Muzy 2016) with `F` defined as the average follow-on response (position / size dependence listed as an
  idealisation of the stated model); Lillo and Farmer 2004 / Farmer et al. 2006 for direction only; hidden_3 retold
  as role-blind reactors on instrument 2 (row 2 has F = P); hidden_2 sentence corrected (follow-on prints evoke only
  on their own instrument); daily cycle stated as peak / trough 1.9-19 with Andersen and Bollerslev 1998 (optional
  data cap at amplitude 0.6 not taken: the siblings with amplitude 0.9 passed check 10); R row re-sourced (E-mini
  mid-price changes); exact ranges (trades 32,541-34,240, 321-433 per instrument per day, kernel median 6.5-17.6 s,
  10-15 % beyond 100 s, 10-27 % within 2 s, burst laws and delay shapes); reacting population named; hidden_6 called a
  more-to-less active hierarchy.
- Verifier (parallel stream): `dev/shared/verifier_template/` copied (Dockerfile, test.sh, isolate_packages.py
  verbatim), test_state.py adapted in the task-specific parts only (4-key contract, one class per dataset); controls
  package from #382876's structure plus #404444's package-bypass controls.
- Correct alternatives (`solution/evidence/alternatives.py`, run LIVE): `alt_mmpp` (free 8-state MMPP level, R from
  the counted decision-level matrix, f from label counts; 340 sweeps, seed 11), `alt_ar` (log-AR(1) level, banded full
  transition, C counted; 320 sweeps, seed 23); both share the reference's label sampler and kernel code.

## 6. instruction.md: drafted by Claude (author's standing choice) — disclose every sentence

Written fresh for this task (not an edit of #393492's or #382876's text); the execution, sandbox, package, pass/fail
and closing sentences are the repository's current required wording (from #404444 v1.2.2 / #382876). Sentences, in order:
1. Title "Responses to Primary and Follow-on Trades".
2. Objective-first opening: estimate how many decisions one trade evokes when it is the first trade of its decision
   and when it is a follow-on trade of a burst, the decision-level reflexivity and the endogenous share; development
   record paths; true values not provided; 30 days, one exchange trading around the clock.
3. Files: trades.csv (time, instrument; seconds since 00:00, sorted, ms; labels 0-2), record.csv (start / end 0 and
   2592000), complete record, no trade before start affects it.
4. Decisions: one decision per trade; primary trade = first trade, follow-on trades = later trades; exogenous or
   evoked by one parent; intensity L_i(t) s_i(t); shape repeats daily, max / min within any hour <= 1.8 (generated
   <= 1.704); level form not given, exogenous (not influenced by trades or decisions), instruments independent with a
   common law, same distribution at every t, SD <= 0.9 x mean (generated CV <= 0.795), corr >= 1 - u/1200 for
   u >= 30 s (tightest margin +0.0015, hidden_5).
5. Bursts: any decision; follow-on trades on any instrument 0.01-2 s after the primary (true clock, ms clause);
   follow-on trades never followed by trades of their own decision; one count law for every primary instrument,
   variance <= 10 (generated <= 4.29 including zeros); instruments and delays independent given the number,
   instrument law may depend on the primary instrument, one delay law; laws not given, may differ between datasets,
   independent of time, level and cause; decisions independent; nothing marked.
6. Causes and responses: cause inheritance; every trade evokes with a strength depending on its role; intensity
   contributions P g_j (primary) and F g_j (follow-on), additive; F <= P entrywise in every dataset (stated fact,
   input-domain rule); one kernel for both roles, family and ranges.
7. Reflexivity: K[i][j] = expected decisions on i evoked by the trades of one decision with primary on j (primary
   and every follow-on trade); R = spectral radius of K, growth factor per generation of decisions; R < 0.6 in every
   dataset (generated <= 0.495).
8. Deliverable: estimate.py, helper files, the run command, four keys and their shapes ("entry j of inner list i").
9. Additional datasets: 32,000-35,000 trades (generated 32,622-34,240), at most 1.03 times the largest development
   dataset (34,240 / 33,419 = 1.0246); limits, sandbox, reset, exit status, read-only (current required wording).
10. Packages with the permitted dependencies (required wording).
11. Accuracy paragraph with the four tolerances (from calibration) and the variant-13 sentence; closing line.

## 7. Calibration (2026-11-11, laptop fits, 4 workers)

First run (v0 code, fits kept in `dev/task-392869/cal_v0/`, not used for any tolerance): 48 correct-method fits
(reference k = 0-3, alt_mmpp / alt_ar k = 0, 1) worst 0.0448 / 0.0500 / 0.0232 / 0.0285. The 0.0500 was ONE fit,
alt_ar on hidden_1 k = 1, which returned `followon_response[1][1] = 0.0` exactly (true 0.05; reference 0.028,
alt_mmpp 0.029 on the same file; every other correct fit within 0.024). Diagnosis: an entry of P or F estimated at
exactly 0 is an absorbing state of the stochastic EM shared by all three methods (no child can be attributed to a
parent role whose response is 0, so the next M-step returns 0 again); it can hit the reference too. Fix (method
defect, not tuning): half a pseudo-child per entry in `update_responses` (`PSEUDO = 0.5`; a true zero moves by at
most 0.5 / kernel mass of the parents, below 2e-4). Every calibration and control fit re-run with the fixed code
(`jobs_v1o.txt`, 87 fits; the smoother controls do not use estimate.py and were kept). Tolerances are computed from
the re-run fits only, with the rule fixed before any result: smallest multiple of 0.005 >= 1.25 x the worst |error|
of the correct methods.
v0 controls for the record (shipped files, worst check / v0-provisional tolerances 0.06 / 0.03 / 0.03 / 0.03): pooled
1.26-5.38, followzero 1.71-5.14, nolevel 2.27-4.03, noburst 10.7-14.5, noinherit 5.2-8.5, smoothers 12.8-17.5.

Re-run results (v1 code, 48 correct-method fits): worst 0.0434 (P, reference hidden_1) / 0.0224 (F, reference
hidden_1 k3) / 0.0200 (R, reference hidden_4 k2) / 0.0265 (f, alt_ar hidden_2) -> TOL_BP 0.055, TOL_BL 0.030,
TOL_R 0.030, TOL_F 0.035 (`solution/evidence/calibration_table.txt`). Reference on the development files at most
0.027 / 0.018 / 0.015 / 0.021. Margins (worst check / tolerance per shipped hidden file, `control_margins.txt`; every
control fails 6 of 6): pooled 1.05-6.2 (hidden_4 narrowest: f 1.05, F 1.03, P 0.98, R 0.98), followzero 2.0-6.0,
pooled_nolevel 2.5-8.8 (added after the review rule on cancelling mistakes), noinherit 4.4-7.3, nolevel 2.0-3.6,
noburst 12.5-17.0, smoothers 12.8-17.5. Laptop runtimes with four fits at once: reference 85-160 s, alt_mmpp 70-85 s,
alt_ar 175-195 s per file.

Instruction similarity (word-sequence ratio): the first draft was 0.87 vs #382876 (paragraphs followed its order and
phrasing too closely); every non-boilerplate paragraph rewritten: 0.52 vs #382876, 0.44 vs #393492, 0.43 vs #404460.
estimate.py: 10 % identical lines with #393492's, 21 % with #382876's (generic helpers: kernel, pair list, FFBS).

## 8. Pre-upload review (read-only subagent, REVIEW_CHECKS + CLAUDE.md) and fixes (2026-11-11)

No blocking defect; fixed: instruction padding (lead-in sentence before the P / F definition; the R gloss "factor by
which the number of decisions grows" removed); stated-class edge of the daily shape (added "over any 10-minute period
no more than 1.12 times", generated at most 1.094; checked in facts.txt); input-domain invariants stated: the level is
log-normal at every time, a follow-on trade is on the primary trade's instrument with probability at least 0.6 and
otherwise on one of the other two with equal probability, P[i][j] <= P[i][i]; "None of these laws is given" ->
"The count law, the delay law and the probabilities of staying on the primary trade's instrument are not given";
contract wording ("a list of three lists of three non-negative numbers", "a list of three numbers"); "Errors are
absolute and are taken" -> "Errors are taken"; "For one dataset, a single law" -> "Within a dataset, one law".
README: 24-bin profile approximation with its size (up to 29 % within an hour at amplitude 0.9), the c >= 2 s row
(bounds the in-window reaction mass, 10-27 % generated, at most 47 % in the stated class), the full lag histogram,
unsupported "its own simulations look right" / "converges without warning" sentences removed, F / P cross 0.25-0.63.
The images were built before these edits; none touches tests/ or solution/estimate.py, so every Docker result holds.

## 9. Final validation (final version, real images, 2026-11-11)

`dev/task-392869/evidence/run_final.sh` (streams A and B in parallel; `solution/evidence/validation.txt`):
offline oracle (agent image, --network none, solve.sh) exit 0, 187 s, artifact sha256 = solution/estimate.py; five
verifier runs on it: reward 1 each, 34/34, sessions 327-499 s, byte-identical diagnostics.json (sha256 302ec394...);
in-image errors at most 0.046 / 0.022 / 0.019 / 0.027 (worst ratio 0.83; not added to the calibration rule, which
stays the pre-registered 48 laptop fits). Stream B: alt_mmpp live reward 1 (395 s), alt_ar live reward 1 (933 s for
six files, about 155 s per file); every other control as expected (33 controls incl. the four package bypasses);
fault probes (collection error, 20-s backstop, SIGTERM, SIGKILL) leave reward.txt = 0; isolation ALL PASS (incl.
CPU, memory, disk, late-exit paths); regeneration byte-identical incl. ground_truth.json (sha256 81619a91...).
`make_upload.py --check 392869`: OK.
Not run (author's decision): blind / model trials. Not run (time): local Harbor runs, profile scans.
Regenerable data (dev/task-392869/val, shipped, specs_check, alt, proto/data, proto/out, cal_v0) are not for commit.

## 10. Author actions

1. Review instruction.md (drafted by Claude; sentences in section 6, rewrite in section 7, edits in sections 8 and 11)
   and disclose it.
2. Upload uploads/task-392869.zip (v1.0.1, section 11), then `python tools/make_upload.py --mark-uploaded 392869`.
3. Open risks: no trials (pass5 robustness unproven); narrowest control margin pooled on hidden_4 (1.05, by design
   F / P about 0.5 there; 2.2-6.2 on the other files); both correct alternatives share the reference's label sampler
   (stated in README); README is longer than the 40-90-line guide (premise and controls tables required).

## 11. Platform Oracle Check FAIL and v1.0.1 (2026-11-11)

v1.0.0 (zip sha256 8379afdf...) was uploaded 2026-11-11 (recorded with `--mark-uploaded 392869 --on 2026-11-11`).
Platform script validation, Oracle Check run 272030: 3 oracle trials, each 33 of 34 checks, reward 0. The one failure
in every trial was `test_package_allowlist`: `permitted six failed: ModuleNotFoundError("No module named 'six'")`.
All 30 science checks and the other isolation checks passed. Cause: the Dockerfiles pinned only numpy, scipy, pandas
and numba, so the platform's fresh build resolved `python-dateutil` to its newest release (4.0.0), which dropped `six`.
The test requires the instruction's permitted dependencies (incl. `six`) to be importable, so the oracle failed. This
is the #404444 defect of the same day; the `make_upload.py` closure rule (bfab36db) landed after the v1.0.0 build.

Fix (v1.0.1): both Dockerfiles pin the whole closure at the versions of the validated images (read from them):
`llvmlite==0.43.0 python-dateutil==2.9.0.post0 six==1.17.0 pytz==2026.5 tzdata==2026.5`; tests/Dockerfile also
`iniconfig==2.3.1 pluggy==1.7.0 Pygments==2.21.0`. task.toml version 1.0.1.
Also ported from the pull of 6bb99b6c: the pass/fail sentence variant 13 is retired (Evaluation framing FAIL twice).
Instruction edit to disclose (Claude-made): "The task is solved only if the deliverable meets every listed bound on
each of the six additional datasets; meeting only some bounds does not satisfy the task." ->
"The deliverable must meet every listed bound on each of the six additional datasets; meeting only some bounds is
insufficient." (variant 15, the judge's own rewrite).

Fresh-build check (`dev/task-392869/evidence/fresh_build_check.sh`, from #404444's; log in
`dev/task-392869/evidence/logs/fresh_build/`, summary in `solution/evidence/validation.txt`): both images
rebuilt with --no-cache --pull, every distribution, version and file identical to the validated v1.0.0 images except
the empty pip REQUESTED markers of the newly named packages. Offline oracle exit 0 (146 s), output identical; verifier
run reward 1, 34/34, diagnostics.json sha256 302ec394... (identical to the five v1.0.0 runs); package controls nop /
unlisted_package / site_bypass / isolated_bypass / guard_strip / ensurepip_wheel 0, direct_dependency / empty_workdir 1.
Science numbers unchanged (no data, estimator or test change), so the v1.0.0 validation (section 9) stands.
Platform hardware: the three platform trials gave identical diagnostics among themselves (sha 28fe265c...) but differ
from the laptop's (another floating-point path of the stochastic EM); worst errors 0.048 / 0.023 / 0.020 / 0.028,
at most 0.87 of the tolerances (laptop 0.83). Stated in the README.

Audit (CLAUDE.md: a flagged defect is checked in every task): 27 other task folders still pin only the four top-level
packages (all but #392869 and #404444); owned by other sessions, not changed here.

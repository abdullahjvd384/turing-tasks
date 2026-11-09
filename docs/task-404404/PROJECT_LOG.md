# Task #404404 — PROJECT_LOG

## 1. Brief (2026-11-09)

Author's brief: study #393474 (call-salience-dispersion) in depth and build a new, complete, highly challenging task that is
strongly similar in mathematical structure, reasoning requirements and complexity, with a meaningful new mathematical
challenge (closely related variant or cross-domain adaptation). Adversarial difficulty first; reference solution, independent
verifier, tests; no model evaluations, no benchmark credits; latest project instructions; maximum parallelism (all cores free).
instruction.md: drafted by Claude as in the earlier sessions (author's standing choice), every sentence listed for disclosure.

**New laptop (first session on it).** Machine: 12 logical cores, 8 GB RAM (about 1.4 GB free at start), Docker Desktop 29.9
running (VM 3.6 GB, 12 CPUs), no images. No `.venv`, Python 3.15 only, no WSL Ubuntu (Harbor not installed; CLAUDE.md forbids
local Harbor runs, so it is not needed), network about 50 KB/s. Setup done in this session: uv 0.9.5 (user pip),
`.venv` with Python 3.11 + numpy 1.26.4 / scipy 1.13.1 / pandas 2.2.2 / numba 0.60.0, the pinned base image
`python:3.11-slim@sha256:9534e5a8...` pulled and a cache image with the pinned pip layers built (same RUN lines as every
task Dockerfile, so task images reuse them).

Session start: `make_upload.py --check all` run. No zips and no upload register exist on this laptop (`uploads/` holds
only README.md and `submitted/`), so `PLATFORM COPY AT RISK` / `UPLOAD STATUS UNKNOWN` cannot fire here. Open refusals of
other tasks (381730, 381775, 382876, 390027, 392739, 392762, 392870, 393406, 393413, 393490, 393492, 393534, 394683, 404444,
404460; mostly CTRF parametrize, README plot and live-alternatives rules) belong to those tasks: reported to the author,
not touched. OK: 381774, 392869, 393474, 393540, 404499, 404510. No folder, log or git history exists for #404404
(`git log --all -- '*404404*'` empty).

## 2. What #393474 is (studied: instruction, README, PROJECT_LOG, estimate.py, generate_data.py, tests)

Three-species linear Hawkes process of call times at one recorder (30 days, 49.5k-68.7k calls), truncated Lomax delay
(c 2-20 s, gamma 0.7-1.5, support 600 s), exogenous calls L_i(t) s_i(hour) with a hidden activity level of unstated form
(corr >= 1 - u/1200, sd <= 0.9 mean), unlabelled co-evoked clusters within 2 s of exogenous calls, and an i.i.d. per-call
salience nu (mean 1, support [0, 8], law unstated, 1 <= V <= 3, E nu^4 <= 8 (E nu^2)^2). Scored: A (TOL 0.025), rho(A)
(0.015), realised response fractions (0.035), Var(nu) (relative 0.185). Reference: stochastic EM over every call's latent
cause with the salience collapsed (E[nu | n, m] in each label weight), 41-point nonparametric mixing law, FFBS level,
Janossy cluster law, 600 sweeps. Its difficulty: Poisson-offspring models cannot produce V (-86..-96 %), slow escape from a
Poisson start; the level crux was weak (hourblocks failed only hidden_5, by 1.03x).

Lessons carried over from the latest sibling (#404510, same brief, seismology): its "approximately correct" shortcut
(thinned intensity) and a generic smoother at middle widths passed AFTER the build. Here every approximate shortcut and the
smoother at several widths are tested in the kill-fast prototype, before any build.

## 3. Idea (Phase 1)

Excluded (already used on this family or killed): co-evoked clusters alone (#393534), bursts with cause inheritance
(#393492), storage selection (#392708), unrecorded species (#381774), i.i.d. per-call salience (#393474), post-alarm
silence (#392739), lockout dead time (#393448), trading plans (#394683), level-modulated responsiveness (#404444), heritable
burstiness (#404460), temporal aggregation (#404499), short-term aftershock incompleteness (#404510), sampled logging
(#393540), counterfactual load (#392762), venue / poll / interval-rounded times (#392869, #393406, #393413); killed:
duty-cycled recording, unlogged masking, Neyman-Scott centres, classifier confusion, duplicates, queue-observed Hawkes,
cause-dependent productivity ("a one-line change once stated"). Solved families: NPMLE frailty + event-triggered visits,
homogenisation, linear branching with known detection, Gibbs inhibition with a smoothing crux.

Candidates considered (argued):
1. Receiver-specific salience (a call's salience differs by listener species; score the cross-receiver correlation).
   Killed on paper: cross-species sibling pairs are about 1/5 of all sibling pairs, so the covariance error would be
   about +-0.3 (from #393474's V precision), too wide for a correlation target.
2. Bounded / under-dispersed offspring (each neighbour answers at most once). Weak novelty: #393474 with the sign of the
   dispersion free; same weak identification.
3. Exchange-triggered (eavesdropping) responses: a call pair of two species evokes the third species (quadratic Hawkes,
   documented eavesdropping on song contests). Novel, but once stated it is one extra intensity term on observed pairs
   (first-order, explicit likelihood): a one-line change for a careful agent.
4. Two-level dispersion (episode x call). Identification of the split rests on parent-child correlation (third order):
   risky. Kept as a fallback.
5. **Episode urgency inherited down the response chain (lead).** Every exogenous call starts an episode whose stimulus
   (for example a predator) has an urgency nu, not recorded; the exogenous call, its co-evoked calls and every response
   descending from them carry the same nu (all calls of a mobbing episode concern the same predator; threat level is
   encoded in mobbing calls and transferred between species: Templeton et al. 2005, Templeton and Greene 2007, Hetrick and
   Sieving 2012). A call with urgency nu evokes Poisson(nu A[i][j]) responses. Episode urgencies are i.i.d. from a law of
   unstated form with mean 1 and bounded support (nu_max rho(A) < 1 for stability). Scored: A (expected responses of an
   episode-average call, i.e. averaged over the urgency law of the episodes), rho(A), the realised response fractions, and
   Var(nu) over episodes.
   - Default attractor, by construction: urgent episodes produce many more calls, so the recorded calls over-represent
     high urgency (size bias). Every per-call model (plain Hawkes, #393474's i.i.d. salience) estimates
     A E_calls[nu] = A E_F[nu S(nu)] / E_F[S(nu)], S the episode size: two-point example (V 0.5, rho 0.4) +34 %, (V 0.74)
     +64 %; and its variance from sibling pairs is the tilted one (-58 % in the V 0.5 example).
   - Correct treatment: urgency per episode (latent cluster label shared by a whole subtree; moving a call moves its
     subtree between episodes, a non-local Gibbs move), or the first-generation insight (children of exogenous and
     co-evoked calls are an unbiased sample of the law).
   - Open questions for the prototype: (a) do episodes overlap enough that a time-local responsiveness smoother does not
     recover A; (b) is V identified within a fair relative bound; (c) margins of the plain, i.i.d. and smoother controls.

## 4. Kill-fast bench of candidate 5 (episode urgency), 2026-11-09: KILLED

`dev/task-404404/proto/`: `gen.py` (six bench specs b1-b6, 30 days, 38-57k calls, 16-20k episodes; urgency laws
two-point / beta / three-point / truncated log-normal / uniform, V 0.28-0.80; call-weighted mean urgency 1.15-1.34),
`fit.py` (stochastic EM; modes plain, gen1, episode = per-episode urgency with subtree moves (Neal algorithm 8),
local:w / localx:w = time-varying responsiveness smoothed with width w, normalised to time mean 1 / exogenous-call
mean 1), `evalb.py`, `run_jobs.py`; #393474's own estimate.py run unchanged as the i.i.d.-salience control.
Results (`res/*.json`, worst |dA| / d rho / dV):
- episode (wide start, 300 sweeps): 0.005-0.015 / -0.001..+0.007 / -16 %..+12 % on all 12 files. Correct.
- plain 0.046-0.099 / +0.05..+0.14; #393474's estimator 0.050-0.072 / +0.05..+0.10, V +92..+279 %; gen1 (children of
  episode-opening calls vs of responses) 0.018-0.029 / -0.02..-0.05 (misattribution between the two parent types);
  episode from a narrow (near-Poisson) start 0.014-0.036 / +0.01..+0.04, V -35..-55 % (slow escape, as in #393474).
- **The time-local smoother kills it.** Its bias in A changes sign between widths of 5 and 10 min on every file
  (30-day files), and at the crossing width the variance of the smoothed responsiveness is also close (b3 local300:
  0.013 / -0.014 / +3 %; b6 local600: 0.005 / -0.000 / -13 %). Compressing the same calls into 12 days (rate x 2.5,
  64-70 % of calls already have another episode's call within 60 s) only moved the crossing to 3-4 min: b2c local240
  0.007 / -0.000 / +1.7 %, localx240 0.010 / +0.003 / -1.0 %; b1c localx180 0.012 / +0.005 / -27 %.
Reason: heterogeneity shared by temporally clustered calls (an episode) is equivalent to a time-varying responsiveness,
so a generic smoother at a tuned width (chosen by likelihood or cross-validation) recovers it; this is #404510's failure
in another form. Lesson: the new crux must be fine-grained (vary call by call, not smoothly in time), as #393474's
per-call salience is. Queues stopped by PID; no build started.

## 5. Candidate 6: finite listener pools (lead after the kill)

Each species has a small number L_i of individuals within hearing range (1-3, not given, fixed per dataset). Each
individual answers a given call at most once (the caller does not answer itself), with probability nu q_ij, nu the call's
salience (i.i.d. per call, mean 1, law unstated, bounded so that nu q_ij <= 1). So the species-i answers to a species-j
call are Binomial(L_i - [i = j], nu q_ij), A_ij = (L_i - [i = j]) q_ij. Sibling pairs: across species the excess is
(1 + V) (salience); within a species it is (1 + V)(1 - 1/M_ij) (finite pool, M_ij listeners), so the two effects can
cancel in pooled diagnostics (a Poisson model passes its own dispersion check) and a mixed-Poisson model (#393474's)
reads the within-species deficit as a low salience variance. Fine-grained: no time-local estimator can represent it.
Kill-fast plan: generator gen2.py, reference fit2.py (binomial offspring with collapsed salience; L oracle first,
then estimated), controls: plain, #393474's estimator, local smoother.

### 5a. Kill-fast bench of candidate 6 (2026-11-09, `proto/gen2.py`, `proto/fit2.py`, bench c1-c6, oracle census)

Specs c1-c6: census (1,1,1), (2,2,2), (1,2,3), (3,3,3), (2,1,2), (1,1,2); salience V 0.35-1.26; 39-67k calls.
Complete-information offspring dispersion index (true parents) 0.97-1.37: on c1 (V 1.20) 1.04, on c5 0.97, on c6 1.07,
i.e. the pooled answer counts look Poisson (the cancellation the crux relies on).
- Information wall (`proto/infowall2.py`, NPMLE of the salience law from the TRUE answer counts): V 1.191 / 0.851 /
  0.745 / 1.240 / 0.311 / 0.844 for truth 1.200 / 0.851 / 0.768 / 1.260 / 0.345 / 0.857. Identified.
- Reference (binomial answers, collapsed salience, 25 inner EM iterations of the law per sweep, 400 sweeps), two
  starts (dispersed: half the mass at 0; low: uniform on [0.5, 1.5]): worst |dA| 0.006-0.016, d rho +0.001..+0.008,
  |df| <= 0.007; V -1 / -6 / -4 / -11 / +4 / -6 % (dispersed) and -4 / -10 / -3 / -18 / +3 / -6 % (low). The two starts
  agree; the weakest file is c4 (three individuals per species: the binomial deficit is mild and the salience less
  determined). A first version with one EM step per sweep and a weakly dispersed start was still climbing at sweep 300
  (V -26..-44 %): not converged, superseded.
- #393474's own estimator (mixed-Poisson salience, unchanged): A, rho, f within 0.02 / 0.015 / 0.016, V -88 / -28 /
  -41 / -23 / -44 / -78 %: it reads the within-species deficit as a low variance; the miss grows as the pools shrink.
  plain (Poisson answers): V = 0.
- Census estimation inside the sampler was tried (profile likelihood of L every 20 sweeps): the labels adapt to the
  current L, so a smaller L looks infeasible and the choice sticks at the start value. Decision: the census is given
  with each dataset (`census.csv`, a territory-mapping survey), not estimated.

## 6. Go/no-go (2026-11-09): GO with candidate 6

Design: census given; hidden pools of 1-2 individuals per species (where the default models fail hardest; 3 only at
the class edge); salience laws two-point / scaled beta / three-point / truncated log-normal with V 0.4-1.2, support in
[0, 3], answer probability nu q_ij <= 0.72; 30-day records with about 40-60k songs; activity level and co-evoked laws in
#393474's ranges. Scored: A, rho(A), realised answer shares, Var(nu) (relative). Story re-told for songbird
counter-singing (daily peak moved to 05-08 h before any shipped file). Time-local smoothers have nothing to fit (the
salience is per call). Strict check-10 premise review by a read-only subagent started on the draft table
`dev/task-404404/premise_table.txt` before the shipped files are generated.

## 7. Physical premise: three strict check-10 reviews (read-only subagent), generator redesigned (2026-11-09)

Review 1 (songbird counter-singing story on the #393474-style generator): FAIL. 24-h cosine shape gave ~30 % night song;
co-evoked songs of the same 1-2 males and no per-male refractoriness let one bird start overlapping songs; heterospecific
answers as strong as conspecific without a mechanism; 'weather' for levels independent between species; 600-s reply tail;
'duels'. Also found: the val/ files predated the dawn-peak edit (regenerated).
Redesign (tasks/task-404404/tests/generate_data.py, event-driven): every song belongs to one male; dawn-peaked daily shape
(peak 05:00-06:30, daytime plateau, dusk bump, night floor); no co-evoked calls; answers 0.3 s + truncated Lomax on
[0, 120] s; interspecifically territorial congeners (Orians and Willson 1964; Catchpole 1978); a 2-s dead time per male.
The reference followed (no cluster machinery, latency-shifted kernel, 120.3-s candidate window, 48 half-hour profile bins).
Review 2: FAIL (narrow): dawn rate 0.6-1.3 songs/min per male (real 4-15); Acrocephalus analogy (continuous songs); one
level shared by the males of a species; heterospecific up to 0.77 x conspecific. Fixes: rates x 6.25 with the record
shortened to 6 days (same song count, 1,500-2,800 songs per male per day, 3.1-6.0 songs/min at dawn), one activity level
per male, heterospecific per-listener probability <= 0.14 (<= 0.6 x conspecific) where conspecific listeners exist, analogy
removed, territory size stated.
Review 3: PASS, with wording fixes applied (census row 0.2-0.5 ha territories, dawn rate 'at the low end of the cited range',
idealisation 'Poisson-timed beyond the dead time', docstring on the realised matrix). Table:
`dev/task-404404/premise_table.txt` (revision 3); facts `dev/task-404404/evidence/premise_facts_val.txt`.

## 8. Estimand and dead-time mechanics (2026-11-09)

- First dead-time version DROPPED a song that a male would start < 2 s after his previous one (2.7-3.9 % at the low rates,
  9-12 % at the realistic rates). The reference (which does not model the dead time) then read 5 % fewer answers than the
  generating A: validation rho -0.012..-0.027, A up to -0.032. Scored matrix changed to the REALISED answers per recorded song
  (counted from the simulated genealogy; independent of any estimator; consistent with the realised response fraction).
- At the realistic rates (about 25 candidate parents per song) the dropped songs still biased the fit: conspecific entries
  -0.04 (0.154 vs realised 0.205), V -23..-33 % (validation, guard-cut runs). Diagnostic (`dev/task-404404/diag/`, same
  specs, seed offset 1): without the dead time the dense files are fine (|dA| 0.012 / 0.013, |df| <= 0.011, V -9.2 / -0.5 %),
  so the density is not the problem; the lost answers are. Decision: a song a male would start too early is DELAYED until 2 s
  after his previous onset (he sings it as soon as his song is over; no song is lost, about 7 % of answers are shifted by
  < 2 s). Physically the better rule (a bird does not drop a reply because it is still singing).
- Float edge fixed: a song re-scheduled at last + 2 could compute t - last = 1.99999... and loop forever (one validation file
  hung); the test is now t - last < 2 - 1e-9 (files that finished never met the edge, so they are unchanged).
- Speed: on the dense files the reference took ~1.4 s per sweep alone. Exact rewrites: the salience-law EM runs on answer-count
  patterns with multiplicities (censored songs individually), and the kernel objective sums the censoring mass only over the
  last 120.3 s of the record. Now ~0.35 s per sweep alone (0.59 s with nine fits on six cores).

## 9. Delayed songs need the dead time in the model (2026-11-09)

With delays instead of drops, a reference that ignores the dead time was biased the other way (validation rho
+0.009..+0.034, f up to 0.037, V -20..-68 %): every held-back song sits exactly 2.000 s after its singer's previous song and
reads as a very fast answer. Fix 1 (held-back songs): a song exactly 2 s (+-1.5 ms rounding) after a song of its species is
recognised as held back; its spontaneous rate and answer delay density are replaced by their masses over the 2 s before
its onset, the singer's own previous song is excluded as its parent, and its delay enters the kernel likelihood
interval-censored. On the census-(1,1,1) file this alone fixed the fit (|dA| 0.0095, V -8 %). On census-2 species it did
not (|dA| 0.07-0.10, V +32..+91 %): label cross-tab against the true genealogy (`dev/task-404404/diag/held/`) showed the
fit crediting only 55 % of the conspecific answers, fitted conspecific q 0.143 vs true 0.24. Cause: in the 2 s after male X
sings only the other male can sing, so the species' spontaneous rate and the heterospecific answer pools there are halved,
exactly where quick conspecific replies land. Fix 2 (per-male accounting): for a song with B songs of its species in the
previous 2 s, only U = n_i - B males can have sung it: spontaneous and answer weights scale by U / n_i, an answer to one of
those B songs by U / (n_i - 1). Result (six validation files, 400 sweeps): |dA| 0.010-0.024, |d rho| <= 0.010,
|df| <= 0.017, V -8..-15 % (dev_3, V 0.37: -26 %). Both fixes are exact consequences of the stated dead-time rule (no tuning)
and are also in `independent.py`. For a solver they add a trap: a model without the stated dead time reads the 2.000-s
pile-ups as answers and halved-rate windows as missing answers.

## 10. Validation of the final model; alternative fixed; generator queue bug found and fixed (2026-11-09)

**Validation under the section-9 model** (18 realisations, reference 400 sweeps; `independent.py` on the 9 k1 files).
Reference: max|dA| 0.010-0.024, |d rho| <= 0.023, max|df| <= 0.028, V -26 % (dev_3, V 0.37) .. +7 %, mostly -2..-18 %.
`independent.py`: matrix and fractions fine (|dA| <= 0.024) but V -44..-80 % on every file.

**Alternative bug.** Its law update was the histogram of one sampled salience per song (one noisy EM step per sweep, with
labels and saliences sampled jointly). Trace on k1_hidden_1 (true V 1.20): V/mu^2 0.45 at sweep 25, 0.34 at sweep 100,
stuck. Replaced by EM for the law on its 49-point grid given the current answer counts (salience integrated out per song,
25 iterations, pattern-grouped); the sampled saliences still drive the labels and q. From sweep 0 the law starts too
narrow and rises slowly (0.80 at sweep 25, 1.02 at 250, ends ~1.05 = -12 %); holding the dispersed start for the first 30
sweeps (labels form before the first law estimate) approaches from above and settles at 1.13-1.15 (-5 %). Kept: EM law
after 30 frozen sweeps. Shares with the reference: the EM-on-grid idea for the law (not the code); still differs in the
explicit salience sampling for labels and q (Newton), the free-rate 8-state HMM level on 120-s slots, the 49-point grid.

**Generator queue bug (physical premise).** The first shipped generation (pre-registered seeds, data written to the task
folder) was checked with a new facts script (`dev/task-404404/evidence/premise_facts.py`) before any calibration result
was read. hidden_6 reported 11.8 M "delayed" events for 62 k songs: songs that would start inside a male's dead time were
re-queued without limit, so when a male's intended rate exceeded one song per 2 s (semi-Markov level up to ~8 x at dawn)
he built a backlog and sang exactly every 2 s for hours (runs of 7076 songs = 4 h in hidden_6, 516 / 129 / 120 in other
files; answers delivered up to 1.8 h late; 8-42 % of songs exactly 2.000 s after a conspecific song). Not plausible
(cited dawn rates 4-15 songs/min). Fix in `generate_data.py`: a male holds at most one waiting song (a further would-be
song while one waits merges into it and is not sung) and each male's level is capped at 2.5 (dawn rate <= 15/min).
After the fix: longest run of exact 2-s gaps 3-13 songs, 6-17 % of songs exactly 2 s after a conspecific song, 10-16 %
delayed, 1.0-1.6 % merged. The change was made because of the generator facts, not an estimator result: the
calibration fits started on the first shipped files were stopped and are archived unread in
`dev/task-404404/superseded/cal_gen_v0/` (three reference fits had finished; not scored). Seeds unchanged. Old
validation data and fits: `dev/task-404404/superseded/val_gen_v0/`, `val_fits_gen_v0/`. Premise table revision 4 and a
fresh strict check-10 review before the shipped files are regenerated. Validation rerun on 18 new realisations with both
the reference and the fixed alternative on all 18.

## 11. Busy period replaces the fixed dead time (premise review of revision 4: FAIL) (2026-11-09)

Strict check-10 review of premise table revision 4: FAIL. (1) The run-length claim (<= 13 songs exactly 2 s apart) was
false (16 in k1_dev_3). (2) The level cap limited only spontaneous song: with answers a male reached 17.4 songs/min over 10
min and 24-25 songs in 60 s, above the cited 4-15/min. (3) 11-18 % of a lone male's gaps were exactly 2.000 s (10th
percentile of the gap = 2.000 s in every file): a millisecond atom no real singer produces. Minor: merged share misquoted
(0.8-2.2 %), citations worded more strongly than the sources (numeric song rates attributed to Staicer et al. 1996).
Separately, the validation job list of the queue-bug fix wrote every output to one file name (Windows path in glob +
basename); that run produced nothing and was stopped.

Fix (generator): after each onset a male is busy for d ~ Uniform[2, 3] s drawn per song (song plus pause); a song meant
in the busy period is sung at its end (keeps its cause); at most one waits, further ones are not sung; level cap 2.0.
Facts (18 new realisations, `premise_facts.py` now also measures gaps and peaks): the most common millisecond gap value
holds <= 0.08 % of a lone male's gaps, shortest gap 2.000 s, delayed 12-17 %, merged 1.1-2.4 %, dawn mean 3.5-7.5 songs/min
per male, highest 10-min mean 11-15, highest 60-s count 17-22 (continuous singing at the 2-3 s song cycle). Premise table
revision 5 (citations reworded to claim no numeric rates), fresh strict review requested.

Estimators: the 'exactly 2.000 s' recognition no longer exists. Each song carries a latent route sampled with its cause:
free, or held behind one of up to two songs of its species 2-3 s before it (then the singer is that song's singer, his
intended onset lies in (t_l, t_k) with density 1/s for d = t_k - t_l, his spontaneous rate is the species rate / n_i, an
answer to parent p has per-male weight (M_ij - h) / n_i (he hears p unless p is his own), l is excluded as parent, and
the answer delay enters the kernel fit interval-censored on [t_l - t_p, t_k - t_p]). Free: rate and pools scale by the
expected share of free males (each conspecific song g s earlier keeps its singer busy with probability 1 below 2 s and
3 - g between 2 and 3 s; for a lone male exactly P(d < g)). First version weighted a held male's answers by
(M_ij - h) / M_ij: cross-tab against the true genealogy (`dev/task-404404/diag/crosstab.py`, k1_hidden_4) showed the
conspecific answers of the census-2 species inflated (fitted 6870 / 7079 vs true 5225 / 4512, |dA| up to 0.13); with
(M_ij - h) / n_i: 4826 / 4132, all |dA| <= 0.022 after 150 sweeps. Same change in `independent.py` (own code).
Superseded code: `dev/task-404404/superseded/estimate_exact2s.py`, `independent_exact2s.py`.

instruction.md draft started (Claude-drafted, author's standing choice; disclosure list follows when final).

## 12. Answer latency 1.5 s; exponential busy period (premise review of revision 5: FAIL) (2026-11-09)

Validation of the uniform-busy model (first 12 fits, archived in `superseded/val_fits_gen_v2_uniformbusy/`): reference
|dA| <= 0.033, V -46 % on k1_dev_3; the alternative similar. Strict review of premise table revision 5: FAIL on one point:
answers began 0.3 s after the stimulus onset, so 22-40 % of replies started within 1.5 s, i.e. overlapped a 1-2 s stimulus
song, while alternation is the norm in counter-singing. Minor: 4-fold cliff in the gap density at 3 s (uniform busy law),
per-male figures of two-male species were species averages, no numeric source for 60-s bursts of 17-22 songs, pre-dawn
song (0.2-1.2 songs/min at 02-03 h, 1.0-4.0 at 03-04 h for a lone male), pmax misquoted.
Changes: answer latency 1.5 s (generator, reference, alternative, instruction); busy period d = 2 s + Exp(mean 0.5 s)
(estimators: busy probability e^(-2 (g - 2)) for g >= 2, held-route density 2 e^(-2 (d - 2)), hold candidates 2-5 s back,
at most 4; P(d > 5 s) = e^-6 = 0.25 % ignored); site stated in the table (about 60 N, late May, sunrise 03:30-04:00, nautical
twilight through the night); burst rates cited only qualitatively (Liu & Kroodsma 2007) with the absence of a numeric
source stated. Premise table revision 6; strict review requested.
Validation (val3, 18 new realisations, first 11 fits): reference |dA| 0.011-0.029, |d rho| <= 0.014, |df| <= 0.021,
V -2..+7 %; alternative |dA| <= 0.027, V 0..+9 %. The 1.5-s latency separates quick answers from the held-song window
(2-5 s after the singer's own previous song), which removed the V bias of the uniform-busy model.

## 13. Final generation, calibration, controls, stated class (2026-11-09/10)

Premise table revision 6 (strict review: FAIL only on the stated site, 60 N put sunset after the 19:30 dusk peak) ->
revision 7 (51 N, late May, local mean solar time; delay quantiles from the facts file; songs 1-1.5 s; lone-male
peaks): strict review PASS (minor: ranges now also cover the 9 shipped files; clock stated in instruction and README).
Validation of the final model (val3, 36 fits, 18 realisations): reference and alternative |dA| <= 0.036, |d rho| <=
0.015, |df| <= 0.026, V -17..+20 %. Shipped files generated from the pre-registered seeds after that (no estimator had
seen them; the first-generation files of section 10 are archived unread in superseded/).
Calibration (63 fits of reference / independent / exact_variant on the 6 hidden files and the 18 realisations):
TOL_A 0.050 (independent k2_dev_2, 0.0364), TOL_RHO 0.020 (ref k2_hidden_1, 0.0152), TOL_F 0.040 (ref hidden_2, 0.0285),
TOL_V 0.26 (independent k2_dev_1, 0.204). Science controls on the hidden files (all fail on >= 5 of 6 files):
mixed_poisson V -62..-98 %; no_salience / plain / smoothers V -100 %; warmstart V -23..-65 % (rho +0.035 where V passes);
nobusy |dA| 0.08-0.11 on the five files with a two-male species (hidden_1, census (1,1,1), passes); nolevel rho
+0.044..+0.057 (hidden_1 +0.0196 passes); smoother_w5 |dA| 0.035-0.059, smoother_w30 0.072-0.113.

Stated class narrowed after the edge attack (identifiability rule). The first draft stated c <= 10 s, gamma >= 0.7,
level sd <= 0.9 x mean, corr >= 1 - u/1200, variance >= 0.3 and no per-listener floor. Edge set A (all species with
two males, column sums 0.25 with q 0.10 / 0.0375, c 10, gamma 0.7, level jump 1200 s log-sd 0.75, V 0.30): V +85 %.
One-factor variants (V 0.30 each): low V alone +5 %, + slowest delays +37 %, + weak answering -14 %, + level edge +40 %;
at c 7 / gamma 0.75 the delays alone gave +6 %; level sd 0.7 / 1400 s still +41 %; the combined corner with level sd
0.6 / 1500 s and weak q: +53 %, +161 %, +23 % (three sets); with per-listener floors q_ii >= 0.2, q_ij >= 0.06
(generated 0.22-0.26, 0.07-0.18): +23.5 % and -8.9 % (two seeds; the second |d rho| 0.0216 > TOL_RHO, stated as an open
risk). Final stated class (instruction): c 1-7 s, gamma 0.75-1.5, variance 0.35-1.3, level sd <= 0.6 x mean and
corr >= 1 - u/1500 (generated sd 0.49-0.59, time scales >= 1500 s), q floors as above, column sums >= 0.25. Cause: with
weak answering few songs have two answers, which is what identifies the salience variance; a fast, wide level adds
minute-scale clustering that the fit reads as salience heterogeneity.

## 14. instruction.md: drafted by Claude (author's standing choice) — disclose every sentence

Every sentence of `tasks/task-404404/instruction.md` is Claude-written (draft 2026-11-09, numbers final 2026-11-10).
Structure and the execution-contract sentences (paragraph 7 and 8: six additional datasets, the 600-s / 2-CPU /
4096-MB / 10240-MB sentence, sequential runs, no network, unprivileged user, empty working directory and Numba cache,
the seccomp sentence, the reset sentence, exit status 0, read-only deliverable and data, the package sentence), the
pass/fail sentence (variant 13) and the closing line follow the accepted template of our earlier tasks. New content:
title; paragraph 1 (recorder, three congeneric territorial species, three development datasets, 6 days, no ground
truth); paragraph 2 (calls.csv columns, local mean solar time, millisecond rounding, record.csv start 0 / end 518400,
census.csv with n_i in {1, 2}, unknown singer, completeness); paragraph 3 (spontaneous intensity lambda_i a_ik(t)
s_i(t), daily shape bound 2.5 per half hour, level exogenous / independent between males / stationary, sd <= 0.6 x mean,
corr >= 1 - u/1500); paragraph 4 (salience: mean 1, support [0, 3], variance 0.35-1.3, independence); paragraph 5
(answer rule: every other male, at most once, probability nu q_ij, q floors 0.2 / 0.06, latency 1.5 s + truncated
power law on [0, 120] s with 1 <= c <= 7, 0.75 <= gamma <= 1.5, column sums >= 0.25, answers answered in turn);
paragraph 6 (busy period 2 + Exp(0.5) s, waiting song keeps its cause, at most one waits, songs not sung or after `end`
have no salience); paragraph 7 (deliverable: realised matrix R, response fractions, salience variance); paragraph 8
(47,700-62,200 songs, at most 0.995 x the largest development dataset); tolerance sentence 0.05 / 0.02 / 0.04 / 0.26.

## 15. Final validation in the task images (2026-11-10)

Docker Desktop natively on Windows (no WSL on this laptop): every run uses docker create / cp / start, no bind mounts
(run_controls.py, verifier_runs.py, probes.py). Offline oracle run (agent image, --network none, 2 CPUs, 4096 MB,
solve.sh): exit 0, 289 s, artifact sha256 = solution/estimate.py. First verifier pass (TOL_RHO 0.020): five runs reward
1, byte-identical diagnostics; both alternatives live reward 1; all 28 controls as expected; probes and isolation PASS.
The reference's radius error on hidden_2 in the image was 0.0181, above every host calibration fit (worst 0.0152): Linux
numerics give another realisation of the chain. Recalibration with the SAME rule over 87 fits, adding task-image fits
of the correct methods (alternatives live; the reference with seeds 1 and 2 in the agent image, image_seeds.py; the
graded oracle run deliberately not used): TOL_RHO 1.25 x 0.0182 -> 0.025 (reference seed 1, hidden_1); TOL_A, TOL_F,
TOL_V unchanged. No control changes outcome (the radius-failing nolevel misses by 0.044-0.057). Verifier image rebuilt
and every image-based step rerun on the final version: five oracle runs, both alternatives live, the 28 controls,
fault / read-only / regeneration probes, isolation check (results in final_validation.txt and the evidence files).
REVIEW_CHECKS audit (read-only reviewer): instruction joint law made explicit (Poisson given the levels, independent
between males; D independent per answer), three ambiguous phrases fixed, README facts aligned with the evidence,
task.toml 'dead time' -> 'busy period', generate_data.py docstring level bounds updated (docstring only: the
verifier image of the final runs carries the previous docstring text; no executed line differs).
Similarity self-check (scratchpad copy of the removed tool, gate removed by the author's decision a508c5c): instruction
47 %, solution 53 % vs #393474 (shared verifier/control harness: controls.py 96 %, run_controls.py 81 %,
probe_readonly.py 100 %; estimate.py 42 %, independent.py 44 %). Informational.

Not run (author's decision): blind / model trials; difficulty against the roster models is unproven.
Not run (time): local Harbor runs, fresh-seed replicates of the hidden specifications, live runs of the negative science
controls.

## 16. Auto Review FAIL (2026-11-10, score 4.7) on Writing quality check 1; fix (v1.0.1)

Task Data Validation Auto Review: every dimension passed except "instruction.md - Writing quality and form", check 1
alone: "It opens with scenario/backstory rather than the objective; the first sentence is removable scaffolding"
(the sentence "An autonomous recorder in the early breeding season logged the songs of three congeneric songbird
species that defend territories against each other."). The judge classified the invocation, sandbox, socket and package
sentences as contract (exempt) and found no other defect. Same failure and same fix as #381775 (section 7 of its log).

Fix, drafted by Claude, to disclose: paragraph 1 now opens with the objective. New sentence 1: "Estimate how the songs
of three congeneric songbird species that defend territories against each other draw answers: the realised answer
matrix between the species, the share of answers among each species' songs, and the variance of the unrecorded
salience that scales each song's chance of being answered." Sentence 2 now reads "...; each is the log of one autonomous
recorder at one site over 6 consecutive days early in the breeding season." (was "each covers one site for 6
consecutive days"; the recorder and the breeding season moved here from the deleted sentence). "No ground truth is
provided." unchanged. Nothing else changed: data, tests, solution, evidence and README are unaffected, so no
re-validation was run. task.toml version 1.0.1.

Audit of every other task for the same defect: each other instruction opens with the data locations or (#381775)
with the objective; none opens with a backstory sentence.

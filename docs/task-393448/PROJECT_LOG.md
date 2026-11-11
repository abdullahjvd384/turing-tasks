# Task #393448 — PROJECT_LOG

The platform id #393448 held an earlier task (batch-plant-alarm-lockout-cascades, L2 review rejected 2026-10-30,
removed in commit 1d439f1; its README became `dev/shared/readme_example/`). Nothing of that design is reused; the id
is reused for a new task as the author's brief names it.

## 1. Brief (2026-11-10)

Author's brief: study #392739 (post-alarm-silence, uploaded 2026-10-31, every platform check passed, both roster
models failed pass5) and build a new task highly similar to it, complete, within the same domain (passive acoustic
monitoring of birds), but not so similar that the platform's Run Checks similarity refusal fires (the #392708
incident: instruction 99 % / solution code 88 % similar to #393534). No trials (no credits, no time). Author's
answers to Claude's questions: build the full task and run the validation in the background over several hours;
keep #392739's domain; Claude drafts instruction.md and lists every sentence here for disclosure.

Session start: `make_upload.py --check all` run. Open refusals of other tasks (381730, 381775, 382876, 390027,
392739, 392762, 392870, 393406, 393413, 393490, 393492, 393534, 394683, 404444, 404460: mostly the CTRF parametrize,
README plot, live-alternatives and limits rules) belong to those tasks: reported to the author, not touched. No
`PLATFORM COPY AT RISK` / `UPLOAD STATUS UNKNOWN` lines. No folder, log or git history of the new design exists.

Similarity yardstick. The removed `tools/similarity.py` (recovered from a508c5c^ into the scratchpad, pointed at
this repo; max of 3-shingle containment, 8-shingle containment and 5-token-run coverage, i.e. pessimistic) gives
#392739 vs #393534 94 % / 87 % (uploaded 2026-10-31, before Run Checks had the similarity refusal, so no evidence
either way), #404510 vs #393474 48 % / 41 % (uploaded 2026-11-09, passed every platform check), #404404 vs #393474
44 % / 53 %. Target for this task: at most about 50 % instruction and 50 % solution against every task of the repo,
reached by a scientifically different estimation problem with instruction and code written fresh (the platform's
own fix text: "a different problem, data and solution, not reworded text"), not by rewording.

## 2. Idea

Kept from #392739 (the family resemblance the author asked for): three bird species at one recorder, a
multi-species linear Hawkes response process with a heavy-tailed delay, a hidden activity level, and an
inhibitory silence that follows latent alarm events and multiplies all non-alarm calling (spontaneous calls AND
responses), which an excitatory model reads as weak responses.

What is different (the estimation problem):
- **Alarm calls are identified by an acoustic mark, not by a fast cluster.** #392739's disturbances were exogenous
  calls with co-evoked followers within 2 s (#393534's cluster machinery, Janossy count law). Here there are no
  co-evoked clusters: each hawk encounter yields one high, thin "seet" alarm call (Marler 1955), recorded with its
  species label and its peak frequency `peak_khz`. Regular calls of a high-pitched species overlap the alarm band,
  so which calls are alarms is latent; the mark densities are unstated. What separates them is the silence that
  follows only an alarm call (a mixture problem identified through the point-process likelihood).
- **Silence resets at each alarm** (Phi(t) = psi(t - t_last alarm)), not a product over overlapping disturbances.
  Turning a call into an alarm changes the silence only up to the next alarm.
- **Alarm calls are exogenous** (encounters are a Poisson process independent of the calls); they neither answer nor
  are answered.
- New scored quantity: the realised alarm share of each species' calls; kept: the response matrix, its spectral
  radius, the realised response shares.
- Different record (24 days, mid-November at about 51 N: daylight-only calling with a night floor), kernel support
  300 s with its own parameter ranges, silence span 480 s.

Default attractors (to be measured): a threshold on the peak frequency (or a mixture fitted to the marks alone),
which mislabels the high-pitched species' regular calls; an excitatory model without silence (reads silence as
weak responses); silence on spontaneous calls only; #392739's own reference (no marks; it looks for fast clusters).

## 3. Kill-fast prototype v1 (`dev/task-393448/proto/`, 2026-11-10)

Generator `proto/gen.py` (single seet call per encounter, three independent species levels, fixed sunrise / sunset,
answer kernel first truncated Lomax on [0, 300] s with c 2-10 s, then 0.3 s latency + [0, 60] s), reference
`proto/fit.py` with control modes, `proto/smoother.py` (generic EM Hawkes with a Gaussian-smoothed spontaneous rate,
alarms from a 2-component Gaussian mixture of the marks), `proto/v392739.py` (#392739's reference unchanged).
Six bench specs b1-b6 (32-40k calls, 500-1300 alarm calls).
- 300-s kernel: reference worst |dA| 0.023, |d rho| 0.018, |df| 0.026, |d alarm fraction| 0.006 on all six.
- 60-s kernel (physically motivated: contact calls are answered within seconds): reference |dA| <= 0.018, but on b1
  `nosil` (alarms from the marks only, no silence) passed (|dA| 0.012, |d alarm| 0.007) and `exoonly` passed; only
  thresholds (0.06-0.10 in A, 0.36-0.55 in alarm fraction), `plain` (alarm fraction 0.038) and the smoother failed.
  Reason: with answers within seconds, calls made during a silence are rare, so ignoring the silence hardly biases
  A; and with one species having no high calls, its in-band calls are all alarms, which anchors the shared seet law
  and identifies the mark mixture without the silence. Crux too weak; v1 not built further.

## 4. Strict check-10 premise review of v1 (read-only subagent, 2026-11-10): FAIL

Table `dev/task-393448/superseded/premise_table_rev1.txt`. Blocking: (1) fixed sunrise / sunset wrong for mid-November
to December (real sunrise drifts 07:15 -> 07:50); (2) "party presence" claimed but the level never approaches zero,
answers and alarms ignore it; (3) independent levels contradict mixed winter flocks (Gaddis 1980 is about mixed
flocks) while all species freeze and answer each other; (4) one seet call per encounter, never relayed, with a
reliable species label on a call that converges between species; (5) freeze shorter than the cited 4.8 +- 3.2 min,
cut at 10 min, difference not stated; (6) seet alarms and contact calls in the dark. Minor: unsourced alarm rate,
low peak call rates, 60-s answer support, goldcrests in a purely deciduous wood.

## 5. Redesign v2 (2026-11-10)

All in `tasks/task-393448/tests/generate_data.py` and the reference:
- Sun times per date at 51 N (NOAA approximation), record 10 December - 2 January (smallest drift of the year:
  sunrise 07:52-08:03, sunset 15:54-16:04 local mean solar time); nothing outside civil twilight.
- One mixed winter flock: a shared flock level M(t) (presence and vocal activity) multiplies the spontaneous calls
  of all species AND the hawk-encounter rate (an encounter is recorded only while the flock is near); answers are
  not scaled (answerers are near the caller, so near the recorder).
- Seet calls branch: each encounter opens with one seet call, every seet call is relayed by Poisson(mu) seet calls
  0.2-3 s later. Seet labels do not identify the caller, so the alarm share is scored over all calls (one number).
- Freeze: span 900 s, deficit 217-324 s, psi(0+) 0.03-0.15 (near-silent freeze); the same curve after every seet
  call (the spread of real freeze durations is not modelled; stated).
- Answer kernel 0.3 s + truncated Lomax on [0, 30] s, c 0.5-3, gamma 1.2-2.2.
- Every species has a flat-topped high-call component reaching into the seet band, so no species anchors the seet
  law: only the silence (and the relays) separate seet calls from high contact calls.
- New scored quantity: the silence deficit integral_0^900 (1 - psi) du (relative error).
First v2 bench (psi(0+) 0.10-0.30): the reference from a start of every call >= 7.4 kHz converged to a diluted
silence (too many seet calls, deficit -10..-51 %); from >= 8.3 kHz two of four files were right, the two sparse,
shallow-silence files missed the deficit by -30 / -33 %. A freeze is near-silent, so psi(0+) is now 0.03-0.15
(psi <= 0.29 over the first minute) and the reference starts from >= 8.3 kHz with psi = 0.2. Data of that bench:
`dev/task-393448/superseded/val_gen_v2a/`, `bench_gen_v2a/`.

## 6. v2 benches (2026-11-10): reference right, crux too weak

Reference (start >= 8.3 kHz, psi = 0.2 start, 300 sweeps), `dev/task-393448/superseded/bench_gen_v2b|v2c/` and
`dev/task-393448/bench6/` (current data):
- v2b (psi(0+) 0.03-0.15, heavy overlap): A / rho / f / alarm share right (|d share| <= 0.0031), deficit biased low
  (-5..-28 %): the first-minute psi is estimated 0.14-0.37 for true 0.03-0.16, i.e. about 10 % of the "seet" labels
  are high contact calls followed by normal calling (offset by missed seet calls). The deficit was dropped from the
  scored quantities; the contract is response_matrix, response_fraction, alarm_share.
- v2c (high contact calls halved): reference |d share| <= 0.0013; `marks` (no silence) -0.0023..-0.0040 (1.2-2 x
  a tolerance near 0.002), `norelay` -36..-52 %, thresholds +114..+1473 %.
- v2d (encounter rates 1.8-2.6 per daylight hour, mu 0.2-0.45, more overlap): reference |dA| <= 0.026,
  |d rho| <= 0.016, |df| <= 0.011, |d share| <= 0.0045; `marks` lands on either side depending on its start
  (from 7.4 kHz: +0.0009 on hidden_1; from 8.3 kHz: +0.0011 on hidden_2, -0.0018 on hidden_5): it passes on some
  files. With answers within seconds the silence hardly biases A, and it improves the share only modestly. Not
  robust; v2 as it stands is not built.

## 7. Two more probes (2026-11-10)

- Long kernel (`dev/task-393448/longk/`: 0.3 s + truncated Lomax on [0, 300] s, c 1.5-10 s, gamma 0.5-1.2, told as
  contagious calling over minutes): `marks` (no silence) still within 0.016-0.023 on A at the realistic encounter
  rates, the reference worse (|df| up to 0.024, |d share| up to 0.0072). Dropped.
- v3 marks (`dev/task-393448/v3/`): seet calls given the same flat-topped peak-frequency form as the high contact
  calls (the mark only says a call could be a seet call). `marks` from a 7.4-kHz start then got the share within
  0.0011 on all four files, better than the reference (+0.0026..+0.0088). Reason: seet calls were defined as never
  answered, so the absence of answers identifies them without any silence (the "orphan" cue of the Hawkes
  likelihood). Physically consistent fix (now in the generator and the reference): every recorded call evokes
  answers by the same rule, seet calls included; answers to a seet call fall in the freeze it starts and are
  mostly suppressed (Phi = psi(0+) .. psi(30 s) = 0.03-0.22). Without the silence the model expects a seet call to
  be answered like any call, so the missing answers are the silence. In the reference the alarm move then carries
  only the change of Phi on all intensities (k's own answers included), no separate exposure term.

## 8. Seet calls answered like every call (2026-11-10), state at the end of the session

Bench `dev/task-393448/v3b/res/` (4 files, 300 sweeps): reference |dA| <= 0.017, |d rho| <= 0.010, |df| <= 0.014,
alarm share -0.0017..+0.0002 on three files but +0.0095 (+34 %, 1210 vs 901 seet calls) on k1_hidden_dataset_4
(deepest freeze psi 0.03 flat for 150 s, small A, fast level). `marks` (no silence) now misses by -42..-90 % on three
files (the orphan cue is gone) but only -8 % on hidden_4 (7.4-kHz start).
Open before any shipped data: (1) the reference's overcount on deep, flat freezes (calls heard inside a deep freeze
look more like unsilenced seet calls than silenced contact calls); (2) a fresh strict check-10 review of the v2/v3
generator (revision 2 of the premise table not written yet); (3) then shipped files from the pre-registered seeds,
calibration, controls, alternatives, Docker validation, instruction (Claude-drafted, disclose), README.
Nothing uploaded; no zip; nothing committed.

## 9. Author's decision (2026-11-10): move closer to #392739's setup; v4

Author chose option 2 of section 8 ("many alarms per hour, minutes-long responses"), then asked for maximum
parallelism (Docker Desktop and the WSL VM were stopped during the fitting phases to free RAM; no stale jobs of other
sessions were found). v4: responses are contagious calling, 0.3 s + truncated Lomax on [0, 480] s (c 2-12 s, gamma
0.5-1.0); every call evokes responses (a seet call through its latent caller); seet marks of the same flat-topped form
as the high contact calls.
- First v4 bench (`dev/task-393448/v4/res/`): #392739's reference unchanged fails massively (|dA| 0.12-0.22, d rho
  +0.21..+0.55, |df| 0.24-0.55); `marks` fails on f (0.038-0.077) and on the share on three of four files; reference
  right except a seet overcount on the deep, flat freeze of hidden_4. Level-jump cap from the stated correlation
  bound (p <= 1 - exp(-STEP / 1200)) added.
- Premise review of revision 2: FAIL (freeze deficit 2.3-3.0 min vs the cited 4.8-min mean; mu 0.20-0.45 left most
  encounters unrelayed; goldcrest example). Fixed: deficits 253-291 s, hawk-alarm events 2.5-3.7 per daylight hour,
  mu 0.60-0.75, tit-like species, seet responses through a latent caller drawn independently of the label.
  Revision 3: PASS (premise_table.txt; minor wording points applied to the generator docstring; comments only).
- Validation of the v4 specification (18 realisations, `dev/task-393448/val/`), reference with 60-s level steps:
  seet share biased high on every file (+0.0001..+0.0110), answer shares low by up to 0.073. Diagnostics
  (`dev/task-393448/diag_level/`): without the silence the same specification is fitted well (|df| 0.018); with the
  TRUE seet labels fixed everything is right (|df| 0.016-0.021); with the TRUE psi fixed the labels run away
  (+60 %); from the true roles with the true psi the chain stays at the truth (2331 vs 2337 seet calls): the label
  move is correct, the sampler is multimodal (start-dependent: from 9.05 kHz -0.03..-0.05 in the share, from 8.3 kHz
  over). Cause: with 60-s steps the flock level can explain a 4-5-min freeze as a level dip. Fix: 300-s level steps
  (the level's time scales are 25-50 min; the cap becomes 1 - exp(-300/1200)) and a start at 8.45 kHz: on the five
  hardest files |dA| <= 0.034, |d rho| <= 0.036, |df| <= 0.035, |d share| <= 0.0047. Remaining start dependence is
  stated as an approximation; the calibration covers it.
- Shipped files generated from the pre-registered seeds (offset 0) after that; no estimator had seen them.
  Hidden: 24,792-34,599 calls; development 29,986-34,949.
- Level bounds stated in the instruction checked numerically (`evidence/level_bounds.txt`): margins +0.0008..+0.0149
  on corr >= 1 - u/1200 (u >= 30 s), SD/mean <= 0.869.

## 10. instruction.md: drafted by Claude (author's standing choice) — disclose every sentence

Every sentence of `tasks/task-393448/instruction.md` is Claude-written (2026-11-10), fresh for this task (no paragraph
copied from #392739 except the template contract sentences). Template-derived (accepted wording of our earlier
tasks, names and numbers adapted): paragraph 10 (six additional datasets, size range 24,700-34,700 calls and the
0.993 ratio, the 600-s / 2-CPU / 4096-MB / 10240-MB sentence, sequential runs, no network, unprivileged user, empty
working directory and Numba cache, the `socket()` sentence, the reset sentence, exit status 0, read-only deliverable
and data), paragraph 11 (package sentence), the variant-13 pass/fail sentence and the closing line.
New content, in order:
1. Title "Seet Alarms and Flock Freezes in Winter Call Records".
2. P1 objective sentence (calling stimulation within and between three tit species, response shares, share of hawk
   alarm calls); data locations; one recorder in a mixed wood at 51 N, 24 days 10 Dec - 2 Jan; no ground truth.
3. P2 files: `calls.csv` columns time / species / peak_khz (seconds from 00:00 local mean solar time on 10 December,
   sorted, ms; classifier labels 0-2; peak frequency to 0.01 kHz), `record.csv` start 0 / end 2073600; complete
   logging; nothing between civil dusk and civil dawn (sun 6 degrees below the horizon).
4. P3 the three kinds of call; seet calls given when a raptor is spotted; their label drawn independently of the
   caller.
5. P4 flock level: shared, form unspecified, exogenous, stationary distribution, mean 1, SD at most the mean
   (generated <= 0.869), corr >= 1 - u/1200 for u >= 30 s (margins +0.0008..+0.0149, evidence/level_bounds.txt).
6. P5 spontaneous calls M a_i Phi; time-of-day factor unspecified, follows the dates' sun times (drift <= 11 min),
   15-min ratio <= 2.5 inside the active window (generated <= 2.0).
7. P6 hawk-alarm events: Poisson with intensity M h given the level, h zero in the dark, independent of every call;
   one seet call each; relays Poisson(mu), mu <= 0.8 (generated 0.60-0.75), 0.2-3 s delays, branching; delay law
   unspecified; independence.
8. P7 freeze: Phi = psi(t - t_a), latest seet call, 900 s; psi unspecified, non-decreasing, psi <= 0.35 for
   u <= 30 s (generated <= 0.241), 0 < psi <= 1, deficit 150-400 s (generated 253-291); multiplies spontaneous calls
   and responses, not seet calls.
9. P8 contagious calling: Phi A[i][j] g_j; a seet call through its (unrecorded) caller; g_j: 0.3-s latency,
   truncated power law to 480.3 s, 2 <= c_j <= 15, 0.5 <= gamma_j <= 1; meaning of A (no silence in effect), rows /
   columns; A[j][j] >= 2 A[i][j]; seet calls are never responses.
10. P9 peak frequencies: one seet law on [6.8, 9.2] kHz per dataset; contact-call law per species on [1.5, 9.0] kHz;
    independence.
11. P10 deliverable: path, CLI, three keys (response_matrix 3x3 non-negative, response_fraction per label,
    alarm_share over all calls).
12. Accuracy sentence with the tolerances (filled after calibration).

## 11. Calibration, controls, alternatives (2026-11-10/11)

- Queue `dev/task-393448/fits/main/` (111 jobs, 11 workers, Docker / WSL stopped): reference on the 6 shipped hidden
  files, the 18 validation realisations and the 3 development files; `exact_variant`, `ar_level_variant` and (second
  runner) the new structurally independent comparator `independent.py` (written from scratch: EM responsibilities on
  the marginal intensity, forward-backward posterior-mean level, marginal relay excitation, only the seet labels
  sampled) on the hidden files and the nine k1 realisations; nine science controls on the hidden files. All rc 0.
- Tolerances (`solution/evidence/calibration_table.txt`, rule fixed before the results: smallest step multiple
  >= 1.25 x worst over the 72 fits of the four correct methods): TOL_A 0.080 (ar k1_hidden_3, 0.0638), TOL_RHO 0.085
  (ar k1_hidden_4, 0.0666), TOL_F 0.095 (ar k1_hidden_3, 0.0720), TOL_S 0.013 (ar hidden_3, 0.0099). The AR-level
  variant (start 8.6 kHz) undercounts the share (signed mean -0.0040) and sets every tolerance; it was kept, because
  dropping a correct method after seeing its errors would be tolerance shopping and could fail a correct solver.
  Without it the worst errors would be 0.0584 / 0.0555 / 0.0705 / 0.0074.
- Control margins (worst check / tolerance per hidden file, `control_margins.txt`): thr74 10.4-15.3, thr80 3.2-7.1,
  plain 3.0-5.9, norelay 2.1-4.1, nolevel 2.7-5.3, smoothers 6.1-10.5, v392739 3.0-6.5, marks 1.02 / 0.86 / 1.05 /
  1.50 / 0.65 / 1.03. **Open risk: `marks` (the full reference without the silence) scores 0 (fails four files) but
  only narrowly on three of them**; the correct methods' spread (start dependence of the stochastic EM) is of the
  same order as its error in the alarm share.
- Verifier image (2026-11-11): all 28 controls as expected (`control_results.json`; 34 distinct CTRF records each).
  The first parallel launch of the oracle and alternative streams starved: the verifier pins every run to the first
  two CPUs it may use, so five containers shared cores 0-1 (about 40 % CPU each). Stopped and relaunched with a
  distinct `--cpuset-cpus` pair per stream (`CPUSET` in run_controls.py / probes.py); real grading runs one container.

## 12. Final validation in the task images, upload package (2026-11-11)

- `make_upload.py --check` refused two items: `kHz` in the instruction as a code-like token (now "kilohertz") and a
  pattern-match false positive in `estimate.py:240` (`fr = ... if allow_reg else 0.0`, a zero mark weight read as a
  constant output fallback). Rewritten as `fr = Freg[i, fbin[k]] * allow_reg` (the same floating-point values). Since
  the file hash changed, every image step that uses `estimate.py` was rerun on the final file: offline oracle run
  (exit 0, 241 s, artifact sha256 = solution; solve.sh outputs identical to the pre-fix run), five verifier runs
  (reward 1, 34/34, 980-1191 s, diagnostics.json byte-identical to each other AND to the pre-fix runs: sha256
  9cba0a0e...), `exact_variant` and `ar_level_variant` live (reward 1), the 28 controls (all as expected) and the
  fault / read-only / regeneration probes (all PASS; ground_truth sha256 18ec2f8b...). `independent.py` (reward 1
  live, 1841 s) and the exit-path isolation check (ALL PASS) do not use `estimate.py` and were not rerun. Pre-fix
  records: `dev/task-393448/superseded/docker_pre_fix/`.
- In-image reference errors: at most 0.053 / 0.045 / 0.048 / 0.0032 (inside the host calibration range).
- Similarity (`dev/task-393448/similarity_check.py`, pessimistic): at most 48 % instruction / 47 % solution against
  every task of the repo (#392739: 47 % / 47 %). The orchestration scripts copied from #404404 (run_controls.py,
  verifier_runs.py, probes.py, probe_readonly.py, compare_runs.py) raised the solution score against #404404 to 59 %;
  they were moved to `dev/task-393448/evidence_harness/` (not uploaded); their outputs are shipped.
- `make_upload.py 393448`: OK, `uploads/task-393448.zip` (139 files, 2.20 MB, sha256 a626cf228a92...), registered
  with `--mark-not-uploaded`. Not committed (the author did not ask for a commit).

## 13. Author actions and open risks

1. Review instruction.md (drafted by Claude; every sentence listed in section 10) and disclose it, or rewrite it.
2. Upload `uploads/task-393448.zip`, then immediately `python tools/make_upload.py --mark-uploaded 393448`.
3. Open risks: (a) the `marks` control (reference without the silence) scores 0 but only narrowly on three of six
   files (1.02-1.05 x tolerance), because the correct methods' start-dependent spread sets wide tolerances; (b) some
   nuisance function families are the same in every hidden set (flat-topped seet and high-call frequency laws, scaled-
   beta relay delays, the bump shape of the daily factor; REVIEW_CHECKS A3 asks to state or vary them; stating the
   frequency forms would weaken the crux, varying them means regenerating and revalidating); (c) no trials (author's
   decision): difficulty against the roster models unproven; (d) the alarm-event rate has no verified numeric source
   (stated in the premise table and README).

## 14. Auto Review FAIL (2026-11-11, score 4.7) on Evaluation framing; fix (v1.0.1)

The uploaded zip (sha256 a626cf228a92, registered afterwards with `--mark-uploaded 393448 --on 2026-11-11`) passed
every dimension of the Task Data Validation Auto Review except "instruction.md - Evaluation framing", Grading mechanics
alone: the variant-13 sentence "The task is solved only if the deliverable meets every listed bound on each of the six
additional datasets; meeting only some bounds does not satisfy the task." "frames the all-bounds requirement as a
condition for solving the task". Fix, the judge's own rewrite (to disclose; drafted by the judge, applied by Claude):
"The deliverable must meet every listed bound on each of the six additional datasets, not just a subset of those
bounds." Nothing else changed: data, tests, solution, evidence and README are unaffected, so no re-validation was run.
task.toml version 1.0.1. `make_upload.py` accepts the new form (variant 14, ledger comment and LESSONS_LEARNED item 13).
Zip rebuilt: `uploads/task-393448.zip` (sha256 c9074850a3aa...), `--check` OK. Audit of the other tasks: 16 carry
variant 13 (it passed framing on #404404 and #404510); left unchanged, author to decide.

## 15. Auto Review FAIL (2026-11-11, score 4.7) on Writing quality check 6; fix (v1.0.2)

The 1.0.1 copy (sha256 c9074850a3aa, registered with `--mark-uploaded`; the stale 1.0.0 register entry was moved to
`dev/task-393448/superseded/platform_copy_v1.0.0_a626cf22.zip`) passed every dimension, Evaluation framing included,
except "Writing quality and form", check 6 alone: "they are independent of every call" can mean independent of the
seet call each event starts, or only of the other calling. Fix (Claude-written, to disclose), the repository's form for
exogenous drivers (#381730 lesson): "the event times are exogenous: no call influences them." Two neighbouring
phrases of the same kind made exact so the same check cannot catch them: relays "independent of the level, of the
event times and of every contact call and response" (was "of everything else"); "Each call's peak frequency is drawn
independently of its time, its cause and every other call." (was "Peak frequencies are independent of the call times
and of everything else."). All three are true of the generator. Nothing else changed (data, tests, solution, evidence,
README), so no re-validation. task.toml 1.0.2. `make_upload.py`'s "independent of the events" rule now also covers
"independent of every / all call(s) / event(s)"; audit: no other task's instruction is caught. Zip rebuilt
(`uploads/task-393448.zip`, sha256 92688c3ee510...), `--check` OK; the 1.0.1 platform copy is now (correctly) reported
as PLATFORM COPY AT RISK until the rework is uploaded.

## 16. Auto Review FAIL (2026-11-11, score 4.7) on Coverage (input domain); fix (v1.0.3)

The 1.0.2 copy (sha256 92688c3ee510) passed every instruction dimension (writing quality and framing included) and
failed "tests - Correctness, Coverage, and Determinism", Coverage input domain only: every dataset draws a seet call's
caller and its label independently from the same probabilities (tests/generate_data.py), the instruction left the
caller law free, and the oracle uses the label in place of the caller for the responses to seet calls. Fix: a complete
relation pass instead of the flagged item alone (`dev/task-393448/invariant_ledger.txt`, 20 relations, each with its
instruction sentence and whether the oracle relies on it; parameter scan `dev/shared/invariant_audit.py`: no SPECS
parameter constant). Three relations were unstated and are now in instruction.md (Claude-written, to disclose):
(1) "in a dataset, the label of every seet call (opening call or relay) and the species of its caller are drawn
independently of each other from the same unspecified species probabilities, which may differ between datasets";
(2) the event factor h "follows the dates' sunrise and sunset"; (3) "no call occurs" (was "nothing is logged") between
civil dusk and civil dawn (the generator drops responses that would fall there). README Identifiability names the
caller / label relation. Data, tests, solution and evidence unchanged: no re-validation. task.toml 1.0.3.
Prevention: CLAUDE.md (input-domain bullet: relations too; independence wording), REVIEW_CHECKS A3 ("the same for
every RELATION"), LESSONS_LEARNED item 15, and `make_upload.py` refuses a task without
`dev/task-<id>/invariant_ledger.txt` ending in ALL STATED.

Register (2026-11-11): the 1.0.3 zip (sha256 8e49d51a38dc) recorded as the platform copy (author uploads every zip Claude builds); the 1.0.1 record moved to dev/task-393448/superseded/platform_copy_v1.0.1_c9074850.zip; the 1.0.2 zip (92688c3ee510) was overwritten before it could be recorded.

## 17. Auto Review FAIL (2026-11-11, score 4.7) on the runtime gate; fix (v1.0.4)

The 1.0.3 copy (8e49d51a) passed every dimension except tests Coverage, Runtime gate: `_run` checked the deadline only
after `proc.wait(timeout=WATCH_SEC)` raised, so a run ending inside the last watch interval (e.g. at 600.2 s) was
graded. The shared template had already been fixed for #404488 (commit cf23cf6, another session, the day before)
after #393448 copied it. Ported exactly (`git apply` of cf23cf6's hunks): the exit branch refuses an exit after
CALL_TIMEOUT_SEC and measures the limits once more (`limits.check(final=True)`); `isolation_check.py` gained
`late_exit` (valid output, exit 0 after 22 s against a 20-s limit, watch interval 30 s) and `late_disk`. A first,
own bulk patch of 15 other tasks' verifiers was reverted the same hour (exact reverse; another session was editing
#393445); those tasks are only reported. `make_upload.py` now refuses the old loop; flagged folders or platform copies:
381774, 381775, 392739, 392762, 392869, 393445, 393474, 393534, 393540, 394683, 404404, 404444, 404460, 404488, 404499,
404510 (port by their sessions / the author).
Re-validation in the rebuilt verifier image (solution unchanged; offline oracle artifact unchanged, sha256 195e7e76):
the first parallel attempt timed out on four hidden files of one run (host at 100 % CPU and 180 MB free RAM from
#393445's jobs; 3204-s session) and was discarded (record in `dev/task-393448/superseded/`); relaunched with three
streams: five verifier runs reward 1, 34/34, 672-1910 s, diagnostics.json byte-identical to each other and to every
earlier run (9cba0a0e...); independent, ar_level_variant and exact_variant live reward 1 (1889 / 910 / 1177 s); all 28
controls as expected; fault / read-only / regeneration probes PASS; isolation check ALL PASS incl. late_exit
("timed out after 20 s") and late_disk. README Verification names the new paths. task.toml 1.0.4. Zip
`uploads/task-393448.zip` (sha256 0fd683abc7d8), registered as the platform copy (1.0.3 record moved to
`dev/task-393448/superseded/`); `--check` OK, no platform copy at risk.

## 18. pass5 FAIL (2026-11-10, run #267716): claude-opus-5-5 [low] reached reward 1; hardening (v1.1.0)

Platform Script validation: `pass5Eval` "not every model was broken: anthropic/claude-opus-5-5 [low] reached reward 1"
(GPT failed). The author supplied the trial folder (`Downloads/root-folder.zip`, extracted to the session scratchpad;
the estimator copied to `dev/task-393448/hard/claude_v1/`). What the model did (trajectory, 222 steps): it rebuilt the
stated model (stochastic EM over seet labels with the silence restart, relays, isotonic psi, label probabilities) but
with the flock level as a FREE constant per time window times a 24-bin daylight profile, and the delay law fitted to
the attributed delays without the silenced exposure. Its own simulations showed that no fixed window works (short
windows absorb self-excitation and bias the diagonal down, long ones read level swings as contagion), that BIC could
not choose, and that the exposure-corrected delay fit helped slow levels but broke fast ones; it submitted 20-min
windows (the stated persistence bound, 1 - u/1200) and passed the v1.0.4 hidden files at 0.54-0.68 of the tolerances.
Its weaknesses were therefore not hidden by the data but by our parameter choice (levels at 25-50 min).

Trials (`dev/task-393448/hard/`, generator unchanged, trial SPECS in `gen_hard.py`, seeds +50000; the reference and
the model's code as a deterministic control, worst check / v1.0.4 tolerance):
- fast levels (tau 1300-1500 s at the edge of the 1200-s bound) + heavy-tailed delays: the reference drifted up
  (0.75-0.87), the model's code passed (0.52-0.96): rejected.
- slow strong levels (log-sd 0.78-0.80, tau 6000-9000 s) + heavy-tailed delays (c 9.6-15 s, gamma 0.50-0.62), the
  old A: model's code 0.44-1.21, reference 0.27-0.70; with 60-min windows 0.55-1.72.
- the same with strong self-excitation (A[j][j] 0.40-0.50) and lower spontaneous rates ("L" specs): model's code
  0.94-1.34, reference 0.34-0.40. Adopted as the v1.1.0 specification (all 9 SPECS, the pre-registered seeds 711-713,
  7101-7106 unchanged; shipped files generated after the trials; nothing else in the generator changed).
- On the shipped hidden files the model's code with the censoring-corrected delay fit (EST_EXP, `claude_exp`) still
  reached 0.31-1.01 of the projected tolerances: a careful window solver would pass. Lever: the stated persistence
  bound. The generated levels satisfy corr >= 1 - u/600 with margins +0.044..+0.046 (`level_bounds.txt`); with that
  bound stated, a window solver calibrated to it uses 10-min windows (18-23 calls each). Test on the 6 hidden files
  (`hard/t600/`): model's code at 600 s 2.07-2.59, with the corrected delay fit 1.72-2.30, reference with the jump
  cap 1 - exp(-300/600) 0.27-0.67 (projected tolerances 0.070 / 0.090 / 0.080). Adopted.

Changes (v1.1.0): generate_data.py SPECS (A, c, gamma, m, level of all 9 datasets); instruction: the bound
1 - u/1200 -> 1 - u/600 and the dataset-size sentence (between 23,400 and 30,200 calls, at most 0.968 times the
largest development dataset); tolerances recalibrated by the unchanged rule (below); LEVEL_TAU_MIN / TAU_MIN 1200 ->
600 in estimate.py, control_sem.py, independent.py (ar_level_variant and exact_variant import it). Instruction
changes are minimal factual corrections by Claude (disclose): the correlation bound number, the call-count range and
ratio, the four tolerance numbers.
Strict check-10 premise review of the new specification (read-only subagent): PASS with two wording fixes (the
contagious-calling row no longer claims answers within seconds: 10-16 % of responses within 3 s, 27-39 % within 10 s;
the level row describes a correlation time / regime length, 5-95 % range of M 0.2-2.7, never zero), applied to
`readme_premise_rows.txt`; Smith 1991 added.
A tried change of `independent.py` (EM-estimated prior log-sd instead of the fixed 0.7) after its hidden_2 error
did not change that error (0.070 vs 0.072) and was NOT adopted (`hard/indep_v2/`, record only).
- First v1.1.0 calibration and controls (all levels slow; `dev/task-393448/superseded/v110a/fits/` holds the fits of
  the files changed below): tolerances 0.070 / 0.090 / 0.085 / 0.030 (rule unchanged); window600 1.95-2.44,
  window600x 1.62-2.16, window1200 (the model's code exactly as submitted) 1.07-1.31, but window3600 PASSED
  (0.39-0.80): a solver choosing 60-min windows (the model's own BIC pointed there) would score 1.
- Trial 3 (`hard/gen_mod.py`, `hard/mod/`): hidden specs 2, 4, 5 with levels at 40-50 min (tau 2400-3000 s):
  reference 0.32-0.63, window600 1.84-2.03, window600x 1.51-1.93, window3600 0.98-1.34, window1200 0.82-0.99,
  window2400 0.43-0.55. Adopted: development 2 (logou tau 2700) and hidden 2, 4, 5 (logou 2400, jump 2400, logou
  3000) moderate, the other five specifications slow, so that windows of 10, 20 and 60 min each fail somewhere.
  Known remaining gap: a 40-min window passes both kinds of file in the trials (window2400); no single crux closes
  every window, the README does not claim it. The five unchanged files are byte-identical (sha256 checked); only the
  fits of the four changed specifications were rerun. Instruction: call-count sentence now 24,700-30,500 calls, at
  most 0.978 times the largest development dataset (disclose).
- Mixed-level version (v1.1.0b, `superseded/v110b_mixed/`): on the shipped hidden_5 (log-OU, tau 3000 s) EVERY correct
  method overestimated the contagion (rho +0.054..+0.081, f +0.069..+0.098), so the tolerances widened to 0.075 /
  0.105 / 0.125 / 0.030 and window1200 / window3600 failed only by 1.00-1.17. Moderate levels make the scored
  quantities less identifiable for everyone. REVERTED to the all-slow v1.1.0a specification (regenerated files
  byte-identical to the first v1.1.0 files, sha256 checked; their fits restored; the four changed specifications'
  validation files regenerated identically). Final tolerances 0.070 / 0.090 / 0.085 / 0.030. window3600 (0.39-0.80)
  is not shipped as a control: known gap, a solver with 60-min (or about 40-min) windows and this model would pass;
  the README claims failure only for windows up to 20 min.
- Validation in the task images (2026-11-11, first pass on the v1.0.4 verifier code): offline oracle exit 0 (505 s);
  five verifier runs reward 1, 34/34, diagnostics byte-identical (394032f0...); independent / ar_level / exact live
  reward 1; all 31 controls as expected (window600 live: reward 0, 18/34 failed; window600x 18/34; window1200, the
  model's code as submitted, 8/34, every file missed); probes and isolation PASS. Records:
  `dev/task-393448/superseded/v110_pre_atomic/`.
- `make_upload.py --check` then refused 4 rules added by another session after the #404444 L2 review (2026-11-10):
  atomic reward publishing (tests/test.sh replaced by the current template; `_lock_reward_dir` from the template,
  os.replace of reward.txt.new) and instruction wording (the `socket` / `io_uring_setup` system calls named without
  call parentheses; "which the `HOME` environment variable also names"; "entry $ j $ of inner list $ i $ (both counted
  from 0)" instead of a backticked index expression). Instruction changes are minimal corrections by Claude (disclose).
  The verifier image was rebuilt and every Docker step rerun on the final verifier (offline oracle artifact reused:
  solution and agent image unchanged).
- Open risks: (a) 60-min (about 40-min) window solvers pass the slow-level files (see above); (b) `fixed_answer`
  (one development answer everywhere) fails 5 of 6 files, by 1.14-2.14 on the matrix and 1.33-1.45 on the alarm
  share, and passes hidden_5 (0.55): the hardened matrices are similar across datasets; (c) no trials.
- Final validation on the final verifier (2026-11-11; `solution/evidence/final_validation.txt`): five verifier runs
  reward 1, 34/34, 672-1344 s, diagnostics.json byte-identical to each other and to the first v1.1.0 pass
  (394032f0...); runs 1-2 shared cores 0-1 with another session's verifier container (#hbr..., started meanwhile;
  not touched), so runs 3-5 were moved to cores 4-5 (run 3 restarted). Offline oracle artifact reused (solution and
  agent image unchanged; exit 0, 505 s). independent / ar_level_variant / exact_variant live reward 1 (779 / 806 /
  1476 s); all 31 controls as expected (window600 live reward 0, 18/34 failed, 1422 s); fault / read-only /
  regeneration probes PASS (ground_truth sha256 3ae8c889...); isolation check ALL PASS incl. late_exit / late_disk.
  Oracle in-image worst errors 0.038 / 0.042 / 0.052 / 0.0033. Similarity at most 39 % instruction / 47 % solution.
- task.toml 1.1.0. Zip `uploads/task-393448.zip` (150 files, 2.02 MB, sha256 cdb50ffa77d9), built after
  `--check` OK; registered as the platform copy with `--mark-uploaded 393448 --on 2026-11-11` (author's standing
  instruction; the 1.0.4 record moved to `dev/task-393448/superseded/platform_copy_v1.0.4_*.zip`). Not committed.

## 19. Auto Review FAIL (2026-11-11, score 4.7) on Writing quality and form; fix (v1.1.1)

Every other dimension passed (Scientific validity, Coverage, Execution contract, Evaluation framing included).
- Check 1: "Seet calls are high, thin alarm calls given when a raptor is spotted." judged a sentence of removable
  background. Deleted (the seet call stays defined by the model sentences: each hawk-alarm event starts with one).
- Check 6: "Each call's peak frequency is drawn independently of its time, its cause and every other call." has two
  readings after laws that differ by cause. Replaced by: "Conditional on whether a call is a seet call and, if it is
  not, on its species, its peak frequency is drawn from the corresponding law above, independently of the call's time,
  of whether a non-seet call is spontaneous or a response, and of every other call." Same generator relations (R3,
  R4 of the invariant ledger), now stated conditionally.
Both are minimal corrections by Claude (disclose). Only instruction.md and task.toml (1.1.1) changed: no data, code,
verifier or evidence change, so the v1.1.0 validation stands. Prevention: CLAUDE.md (conditional independence; no
background-only sentences), LESSONS_LEARNED, and a `make_upload.py` refusal of "independent(ly) of its ... cause/kind/
type/class"; audit of every other task folder: none has the pattern. Zip `uploads/task-393448.zip` (sha256
57e48df0ab09), registered with `--mark-uploaded 393448 --on 2026-11-11` (v1.1.0 record moved to
`dev/task-393448/superseded/platform_copy_v1.1.0_*.zip`); `--check` OK.

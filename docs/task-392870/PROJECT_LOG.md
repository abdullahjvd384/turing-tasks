# Project log — slot #392870: malware dormancy from doubly truncated incident tickets

Slug `turing/malware-dormancy-doubly-truncated-tickets` (mathematical-sciences / applied-mathematics).
Upload folder `tasks/task-392870/`; generator, calibration, controls in `dev/task-392870/`. Facts
checklist for the author: `docs/task-392870/instruction-facts-checklist.md`.

## 1. Brief and design (2026-10-18)

Author's brief: a task like #382876 (both frontier models failed pass5) but tougher, same method,
advanced, a different mathematics category; **no blind trials** (credit/time; author's decision); every
other rule applies; both models must fail.

Domain: incident analytics. Devices connect to a compromised guest network for a stay; malware
dormancy (infection → activation) is the delay; tickets are filed K days after activation; the export
holds only devices whose **ticket** day is ≤ T; disconnections stopped after T_B (shutdown).

Lessons applied from #382838's reviews: the relative-risk class is stated exactly (connect/disconnect-day
effects of unknown size; interior effects are not estimable at this size, so the class excludes them and
the suite covers every region: none, connect only, disconnect only, both raised, raised + lowered);
exact bounds, no hedges; schema 1.4; #382838 verifier (isolation, no-network, offline test, contract
first); identifiability restrictions (floor 1/20; unimodal, |f'| ≤ 0.3, |f''| ≤ 0.4 on days 1–20).

**New difficulty layer (out of the box): double truncation.** Inclusion depends on the ticket day, so
the normaliser of each device is Σ_k p_k F(T + 1 − k − e), with p the ticket-delay distribution on
0..14 days, unknown and itself right-truncated (K ≤ T − activation). The reference estimates p in
closed form (reverse hazards, Lynden-Bell type) and plugs it in; gradients verified by finite
differences (reference and controls engine, relative error < 1e-7). The ticket-delay class (any pmf on
0..14) is finite-dimensional, fully estimable and covered (six shapes: fast, slow, weekly batches,
flat to 10, late mode at 6, mixed).

Probe (`probe_twist*.py`, logs/probe_*): with the export windows used (T − T_B = 11–13 days for the
long-delay sets), the reference errs by at most 0.06 (median) / 0.19 (q95), while ignoring the ticket
rule (truncating on the activation day, the #382876/#382838 template) errs by −0.14 … −0.35 (median)
and −0.70 … −1.06 (q95). New trap control `activation_trunc`.

Data: seeds 3928703xx (dev) / 3928704xx (hidden); restrictions hold on every set
(`logs/identifiability_restrictions.log`); renames verified byte-identical.

## 2. instruction.md (2026-10-18)

Written by the author from the facts checklist. Edits by Claude at the author's request (**disclose in
the AI-assistance statement**): (1) "double-quoted" names/paths → code spans, title → `#` heading;
(2) **factual fix**: "any two intensity values no more than seven days apart have log values differing
by at most 0.15 per day" → "any two values of this growth rate at most seven days apart differ by at most
$ 0.15 $ per day" (the bound is on the log-growth rate; the original would also contradict growth up to
0.3/day); (3) "For a one-day stay, both day-specific effects apply" → "... apply and multiply" (the
generator multiplies them; "apply" had two readings); (4) "the exported reports" → "the ticket files"
(one term per object). Pending: TOL_MEDIAN / TOL_Q95 after calibration.

## 3. Calibration round 1 and the hidden_1 window (2026-10-18)

Round 1 (60 reference fits): worst reference error 0.160 (median) and 0.412 (q95, hidden_1; its q95 SD
0.16 for all three good estimators). Rule (a) → 0.20 / 0.50. hidden_1 combines the latest ticket delays
(mean 7.3 d) with the shortest export window (T − T_B = 11), so its tail is starved; every other set has
q95 worst ≤ 0.33. Traps at 0.20/0.40: `activation_trunc` (the new double-truncation trap) fails hidden
1–4 in every replicate (q95 −0.6 … −1.4), so it does not depend on hidden_1; every other trap fails every
replicate except the free three-day table (informational: it contains the true structure; passes all six
in 1 of 4). **Fix:** hidden_1 export day 53 → 56 (window 14; T range 51–57 unchanged). Only hidden_1's
files changed; its old rows archived in `logs/superseded_hidden_1_T53_*.jsonl`; hidden_1 re-calibrated.

Round 2 (hidden_1 at T = 56): hidden_1 q95 SD 0.125, worst 0.278; overall worst reference error 0.160
(median) / 0.329 (q95) → rule (a) 0.20 / 0.40 = floor (b) → **tolerances 0.20 / 0.40**. Traps:
`activation_trunc` fails every replicate (q95 −0.76 … −1.12, on four hidden sets); every other trap fails
every replicate except the informational free three-day table (2 of 4). Instruction placeholders replaced by
0.20 / 0.40 (Claude, disclose).

## 4. Controls (2026-10-18)

All 26 controls graded by the final verifier image: as expected except `sieve_coarse`, which failed
`test_q95[hidden_3]`. Its calibration explains it: a half-day lattice + 16 components gives a systematic
q95 bias on hidden_3 (−0.26) and hidden_4 (+0.28); all six pass in 8 of 10 replicates. It is a correct
but cruder method, so it is reclassified **informational** (run_controls EXPECT None, README labels);
the positive evidence is the reference (10/10) and the structurally different smoothed-histogram variant
(10/10, passes the real files). `activation_trunc` (new trap) fails 5 checks on the real files; exploits,
contract and isolation controls as expected; no reward.json left.

## 5. v2 after pass5 (2026-10-18): GPT failed, Opus [low] passed → reporting routes

**Root cause.** v1 stated every part of the model exactly (relative-risk class narrowed after #382838's
coverage review, the export rule spelled out including "even if activation occurred by day T", the delay
class "any pmf, independent of everything"). A fully stated model is solved by a careful likelihood
writer (HARDENING_PRINCIPLES 1): the v1 reference itself is what Opus had to write.

**Fix (new layer, not a formatting change).** Ticket delays depend on the reporting route: the venue's
network monitoring raises the ticket if the malware activated on or before the disconnect day, the owner
otherwise; each route has its own unknown pmf on 0..14 (may be equal), independent of everything else
given the route. Crux: the export probability of an infection at e must sum over every *possible*
activation day with *that day's* route, sum_o [F(o+1-e) - F(o-e)] P_route(o)(K <= T - o), route(o) = S if
o <= b. Two default attractors fail: one pooled pmf (the v1 reference, i.e. the passing v1 approach) and
each device's own observed route for every o (the natural plug-in of the v1 formula). Neither is visible
in a self-check that simulates the agent's own reading.
- Probe (`probe_channel.py`, `logs/v2/probe_*`, v1 reference with a patched normaliser): with the v1 delay
  shapes for owners the traps miss q95 by only 0.2-0.4; with slow owners (mode 8-10 d) by 0.57-1.46 while
  the route-correct fit stays within 0.39 → new pmfs OWNER8 / OWNER10.
- Suite (monitoring / owner): h1 FAST/OWNER10, h2 FAST/OWNER8, h3 FAST/OWNER10, h4 WEEKLY/OWNER8, h5 LATE/FAST
  (monitoring slower: reversed direction), h6 FAST/FAST (equal routes). Dev: FAST/OWNER10, WEEKLY/LATE,
  MIXED/MIXED. Truths unchanged (ground_truth sha a5e9762d…); every hidden file has >= 1,588 devices per
  route with activation <= T - 14 (every delay observable per route); 9-164 one-day stays.
- Reference: per-route reverse-hazard pmfs; export probabilities as one matrix product C (disconnect day x
  activation day) @ D (activation day x lattice); gradients checked by finite differences (rel. err.
  <= 3e-6). Controls engine: same normaliser written separately (`Data.Cx`), `delays=` route/own/pooled;
  new negative controls `pooled_delay`, `own_route`.
- instruction.md: **Claude's minimal factual edit (disclose)**: the delay sentence now states the two
  routes, their own unspecified distributions (may differ from each other and between files) and
  independence given the route. task.toml version 2.0.0, description/keywords updated.
- No blind trials (author's decision, credits). Generator reproduction in the verifier image: identical.

### 5.1 Calibration v2 and the hidden_3 window

Round 1 (v1 shapes otherwise, hidden_3 T = 52, OWNER10): hidden_3 reference q95 SD 0.24, worst -0.557 (tail
starved: slow owners + 12-day window). hidden_3 T 52 -> 54 still gave SD ~0.2 (+0.40 in one replicate), so
hidden_3 became n = 12,000 (stated maximum), OWNER8, T = 54 (archived rows: `logs/v2/superseded_hidden_3_*`).
Final (60 reference fits): worst 0.170 (median, hidden_4) / 0.333 (q95, hidden_3) → rule (a) 1.2 x 0.170 =
0.204 -> **0.25**, 1.2 x 0.333 = 0.400 -> **0.40**; floors (b) 0.20 / 0.40 → **tolerances 0.25 / 0.40**
(median loosened from 0.20 by the unchanged rule; test constant, instruction sentence (Claude, disclose) and
README updated). Reference 10/10 replicates, hist_density (independent engine) 4/4; every trap 0/4:
pooled_delay worst q95 -1.07, own_route -1.02, activation_trunc -1.75, flat_risk, joint_curve, naive,
uniform_stay, cond_lognormal. sieve_coarse, three_positions, smooth_profile, cond_aic not recalibrated in v2
(real-file controls only).

### 5.2 Controls, runs, zip (2026-10-19)

All 28 controls as expected in the final verifier image (tolerances 0.25 / 0.40): reference and hist_density 1;
pooled_delay and own_route 0 (q95 fails on hidden_1-3), activation_trunc 0 (5 checks); every other trap, exploit,
contract and isolation control as before. Harbor oracle x5 = 1 (job 2026-10-19__00-27-55), nop 0; isolation check
all paths pass; generator reproduction identical. README updated (six crux layers, v2 tables). Zip
uploads/task-392870.zip built by make_upload (all checks pass). Author: rewrite/disclose the two instruction edits
(route sentence; median tolerance 0.25).

# Project log — TB-Science task #392739 (`contact-centre-repeat-demand`)

Built with Claude Code on 2026-10-17 at the author's request: "highly similar to #381730 but more
tough, keep the method but advanced, move it to a mathematics category (applied-mathematics,
formal-mathematics, operations-research, statistics) in which the same patterns occur". **No blind
agent trials** (author's decision: AI credit limit and time).

Metadata: `mathematical-sciences` / `operations-research` / `service systems: arrival modelling`;
schema 1.4 new structure (`turing/contact-centre-repeat-demand`).

## 1. Design: why this base

"More tough than #381730 with the same method" = **#390027's model**: #381730 plus a second crux,
one persistent demand level of unstated form **shared** by all channels (a per-channel persistent
level misreads the common swings as cross-excitation). #390027 passed every review, and both
pass5 models failed on it, on 2026-10-17. Its generator, reference, verifier and analyses are
reused unchanged; only the domain, names and parameter values change.

| #390027 (order flow) | #392739 (contact centre, operations research) |
|---|---|
| 3 instruments | 3 contact channels (phone / chat / e-mail queues) |
| trading sessions 09:30–16:00 | operating hours 09:30–16:00, 20 days |
| orders triggering orders, truncated Lomax 600 s | repeat contacts (redials, cross-channel follow-ups), truncated Lomax 600 s, c 1–10 s |
| time-of-day shape | daily demand profile |
| shared market activity level | shared demand-surge level (incidents, campaigns) |
| recording outages | contact-log outages |
| endogenous fraction | repeat-contact share |
| spectral radius | feedback load factor |
| `events.csv` (time, instrument), `sessions.csv` (session, open, close) | `contacts.csv` (time, channel), `days.csv` (day, open, close); `outages.csv` unchanged |

New parameter sets and seeds (dev 611–613, hidden 701–706), same ranges and structure as #390027.

## 2. instruction.md (derived from #390027's final instruction; DISCLOSE)

#390027's final instruction (passed every auto-review check) with **domain-term substitutions
only** (14 exact substitutions, asserted; no "instrument / session / order-flow / trading / event"
left): title; order-flow events → logged contacts of one service centre's three channels;
instrument → channel; trading session → operating day / operating hours; overnight gaps →
overnight closure; background intensity → fresh-demand intensity; activity level → demand level;
recording outages → contact-log outages; triggered/triggering event → repeat contact / causing
contact; file and column names; event counts "17,000–32,000 … 1.5 times" → "17,000–36,000 …
1.7 times" (measured). The author may reword any sentence (facts: `instruction-facts-checklist.md`).

## 3. Measured facts

- Recorded contacts: hidden 17,006–35,953; dev 18,596–20,961; largest hidden / largest dev = 1.72.
- Daily profile: largest change within the first or last hour 1.89×.
- Kernel: c 1–9 s, γ 0.4–0.9 (stated: 1–10 s, 0.4–0.9).
- Level: CV at most 0.795 (bound 1); one-minute correlation at least 0.867 (bound 0.8)
  (`dev/task-392739/evidence/level_bounds.md`).
- `sha256(tests/data/ground_truth.json)` = `d147a2127…5a49bc5e`.

## 4. Verification log

See `dev/task-392739/evidence/runs.md` and the README Verification section.

## 5. Results (2026-10-17)

- **Calibration** (4 replicates × 6 hidden sets, 7 estimators): reference worst 0.046 / 0.047 / 0.056,
  100% of sets, 4/4 joint; `hmm_coarse`, `shared_ar1` 100%, 4/4; per-channel HMM level 0%, 0/4
  (median Δρ +0.25); shared iid 15-min blocks 0%, 0/4 (+0.18); free 15-min levels 62% of sets but
  0/4 joint; one level per day 0%, 0/4.
- **Controls** (20): all as expected, no `reward.json`; Harbor nop 0, no exception.
- **Isolation / network / offline / regeneration**: all PASS.
- **Identifiability** (79 shifts): free kernels min 0.1 nats (hidden_3 isolated channel), with the
  stated kernel ranges min 0.5, median 4.3, none exact.
- `tools/make_upload.py --check 392739`: OK; zip built. Open risk: pass5 (no blind trials).

## 6. pass5 run #95333 (2026-10-17 22:08): GPT-6 SOLVED the task — root cause and hardening

- GPT-6-sol [max]: reward 1 (26/26). Opus: invalid rollout, platform Anthropic workspace API limit
  ("regain access on 2026-11-01"), not a task issue.
- GPT's program (`dev/task-392739/evidence/gpt_trial/root/artifacts/root/estimator/estimate.py`):
  a **nonparametric pooled smoother** for the shared level (2-min bins, all channels pooled, Gaussian
  smoothing ~6 min, ridge prior, alternated EM-style with the excitation fit), "safe windows" that start
  600 s after each open and outage (no unrecorded parents), kernel bounds = the stated ranges.
- **Root cause:** the level changes slowly relative to the excitation (median delays 5–8 s, regimes
  7–19 min) and the stated one-minute correlation bound guarantees that separation; pooling 3 channels
  gives ~100 events per smoothing window, so a smoother tracks the level and the excitation fit is
  unbiased. The design's cruxes (block / per-channel models) only catch agents who pick a wrong simple
  model; a smoother is the natural robust choice and is not caught. #390027's GPT failure was luck.
- Measured (`gpt_experiment/measure.log`, sandboxed, verifier image): GPT's program on 392739 hidden
  sets — hidden_1 Δρ −0.084 (fails here, passed on the platform: right at the edge), others pass;
  on #392762 hidden sets it passes all six (max |Δκ| 0.332 of 0.40, |ΔR| 0.053 of 0.07).
- Hardening experiment (`gpt_experiment/variant.py`): shorter, sharper, larger regimes (dwell ×0.45,
  ≥ 280 s so corr(60 s) ≥ 0.807; log-sd 0.80, CV 0.95) — accept only if the reference passes and GPT's
  program fails at every smoothing width (σ ≈ 3, 6, 10 min).

## 7. Hardened design (2026-10-18) — accepted only after GPT's own program failed everywhere

Experiments (`dev/task-392739/evidence/gpt_experiment/`, GPT's estimator run sandboxed in the verifier
image at many smoothing widths and priors, our reference alongside):
- V1 (regimes ×0.45, log-sd 0.8): smoother passes at σ = 1 min → rejected.
- V2 / V3 (delays ×8): our reference fails 2 sets → rejected.
- C3 (V1 + delays ×3): passes a single-replicate sweep, but calibration showed the smoother at σ = 1.5 min
  as accurate as the reference (joint pass in a replicate) → rejected.
- D1 (C3 + log-sd 1.1): weaker; F1 (two-factor level): promising but needs a new reference → backup.
- **D3 (C3 + log-sd 1.1 + half the fresh-demand rates): accepted.** Calibration (3 replicates): reference
  18/18 datasets, 3/3 joint, worst 0.065 / 0.050 / 0.085 under the unchanged tolerances; smoother at its two
  best widths 0/18 datasets (smallest |Δρ| 0.093); per-channel HMM 0/18; shared AR(1) 15/18.
- Generator: dwell = max(280, 0.45 × old) s (4.7–8.5 min), lev_sd 1.1 (CV 1.534), c × 3 (3–27 s),
  m × 0.5. Hidden sets 8,662–14,178 recorded contacts.
- **Instruction (minimal AI edits, disclose):** kernel range "1 ≤ c_j ≤ 10" → "3 ≤ c_j ≤ 30" seconds; "standard
  deviation is at most its mean" → "at most 1.6 times its mean"; event counts → "between 8,000 and 15,000
  recorded contacts, at most 1.4 times as many as the largest development dataset" (exact, hedge rule).
- Controls on the final verifier: reference 1; smoother σ = 1 / 1.5 / 2 / 6 min all 0 (every dataset fails);
  per-channel 0; isolation, crash, network, exploits as expected; coarse HMM variant (60-s steps) misses Δρ on
  hidden_4 → informational. Harbor nop 0. Offline check and byte-for-byte regeneration pass.
- Identifiability: second-order alone no longer separates (min KL 0.0, by design); identified by the full
  likelihood (reference 18/18). README states this honestly.
- Residual risk: a fresh GPT run could implement a jump-aware latent-state likelihood (as the reference does);
  that is the intended crux, and it is the part both models failed on #381730 and #390027.

## 8. AR Threshold rationale fix (2026-10-18)

AR on the D3 zip: "real-verifier table contains no structurally independent correct implementation
scored as passing" (AR(1) passed only in calibration; hmm_coarse is a re-discretisation and failed).
Fix: an MMPP comparator (finite-state Markov-modulated shared level, K = 14 free levels, one switching
probability, learned jump distribution, Baum–Welch inside the same Hawkes EM). A free K×K transition
matrix (K = 14 and 20) overfit and failed real hidden_1. The parsimonious jump structure
T = (1-p) I + p 1 wᵀ fixed it. Real verifier: reward 1, 0/26 failed, 255 s. Calibration (18 hidden
replicates): 17/18, 2/3 joint, worst 0.068 / 0.076 / 0.089 (miss: hidden_4 rep 1, Δρ +0.076); the
reference reproduced 0.065 / 0.050 / 0.085. Shipped as solution/evidence/mmpp_comparator.py plus
calibration_mmpp.jsonl; README controls, calibration, identifiability, runs and evidence updated.
make_upload gate C2.3a passes. Tolerances and instruction unchanged.

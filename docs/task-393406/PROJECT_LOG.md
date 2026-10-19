# Project log — TB-Science task #393406 (`sorting-hub-fault-cascades`)

Built with Claude Code on 2026-10-19/20 at the author's request: "highly similar to #381730, moved to a
different mathematics domain (applied-mathematics, formal-mathematics, operations-research, statistics)
with the same patterns, made as hard and advanced as possible so both models fail; no trials (AI credit
limit and time); every AR check (qualityChecks, pass5RewardValidation) must pass". **No blind agent
trials** (author's decision).

Metadata: `mathematical-sciences` / `operations-research` / `logistics systems: fault-cascade
modelling`; schema 1.4 new structure (`turing/sorting-hub-fault-cascades`).

## 1. Design

Base: #392869 (the latest #381730 port, built 2026-10-19). It combines #381730's hidden persistent
level, made shared by the three types (#390027), with #392739's D3 hardening after GPT-6 solved it
with a pooled smoother (regimes 4.7–8.5 min, log-sd 1.1 jumps, delays c 3–30 s), plus one type's
timestamps coarsened to the minute.

**The harder layer: TWO of the three types are interval-censored on irregular, known poll schedules.**
Conveyor jams (type 0) are exact to the ms. Scanner faults (type 1) and robot stoppages (type 2) are
stamped with the first poll of their source after they occur. The two sources have independent poll
schedules, with gaps uniform on 30–150 s and 40–160 s (`polls.csv`). Compared with #392869 (one
type, fixed 60-s bins):
- the latent intervals are longer (mean 90 / 100 s) and irregular, so there is no fixed offset to
  subtract;
- two thirds of the events are latent, and the order of a scanner fault relative to a robot stoppage
  is lost whenever their intervals overlap;
- the recorded time is the END of the interval (the next poll), so taking it as exact moves every
  polled fault later and reverses the apparent direction of jam↔polled links.

Prototype on the hidden sets (shipped seeds, `dev/.../logs/proto_r1.log`), level modelled correctly:

| treatment of polled times | result (first spec set) |
|---|---|
| poll time as exact | fails all 6 (entries off by 0.26–0.40, fractions by 0.38–0.57) |
| middle of the interval | fails all 6 (0.24–0.40 / 0.40–0.57) |
| one uniform draw (jitter), never revised | fails 4 of 6 (up to 0.26 on an entry, 0.24 on f) |
| fresh uniform draw every iteration (mean field) | fails 4 of 6 (up to 0.28 / 0.21) |
| imputed from the full conditional (reference) | 5 of 6 within 0.09; hidden_6 0.18 (below) |

**Design fix (identifiability, CLAUDE.md finite-sample rule):** the first hidden_6 was a cycle
jam→scanner→robot→jam with sharp kernels. A cycle over three types always contains a link between
the two polled types. That link's direction is weakly identified when both intervals overlap, so
the reference misallocated A[2][1] (0.22 against 0.40). Shorter poll gaps (20–80 / 30–100 s) gave
0.103, and longer polled kernels (c 12–20 s) gave 0.10–0.12 over three replicates. hidden_6 was
therefore replaced, as the rule requires (change the data, not the tolerance), by strong two-way
jam↔polled links with no polled↔polled link
(A = [[.20,.25,.25],[.30,.06,0],[.30,0,.06]]): reference 0.031–0.048 over three replicates, jitter
0.117. Polled↔polled links stay in hidden_1, 2 and 5 (A[2][1] = 0.12, 0.28, 0.22), where the
reference is accurate. hidden_4's background rates were scaled by 0.75 so that its count stays
within 1.33 times the largest development set.

Domain mapping: a parcel-sorting hub; 20 day shifts 09:30–16:00; a shared parcel-flow level
(trailer unloads, wave releases); event-log outages (whole minutes); the hub control system polls the
scanner controller and the robot fleet manager.

## 2. Files

- `tasks/task-393406/tests/generate_data.py`: generator (seeds 931–933 dev, 921–926 hidden); outages
  on whole minutes; every window start and end is a poll of both sources; gaps uniform on the spec's
  range; a polled fault is stamped with `p[searchsorted(p, t, "right")]`.
- `tests/test_state.py`: #392869's verifier with #392871's deterministic offline probe (no
  getaddrinfo), file names `faults.csv`, `shifts.csv`, `outages.csv`, `polls.csv`.
- `solution/estimate.py`: #392869's shared-level HMM EM with the Metropolis-within-Gibbs move
  generalised to any number of polled types and to per-event intervals [previous poll, poll)
  (neighbour margin = the longest interval); `times=` switch for the crux controls (jitter, redraw,
  poll, mid).
- `solution/evidence/mmpp_comparator.py`: the finite-state MMPP comparator with the same latent-time
  move.
- `dev/task-393406/evidence/`: proto.py, variant.py (design experiments), calibrate.py, controls.py,
  run_controls.py, smoother_core.py (GPT-6's program), oracle_answers.py, isolation_check.py.

## 3. instruction.md (DISCLOSE in the AI-assistance statement)

Derived from the author's #392869 instruction with domain-term substitutions (engagement events →
faults, live channel → parcel-sorting hub, broadcast → shift, audience level → parcel-flow level, file
and column names, type labels). New or changed sentences written by Claude (minimal, factual; the author
may reword them, facts in `instruction-facts-checklist.md`):
1. the polling sentences: "Conveyor jams are recorded to millisecond resolution. Scanner faults and
   robot stoppages are logged only when the hub's control system polls their source, the scanner
   controller for type 1 and the robot fleet manager for type 2: a fault of type $ k \in \{1, 2\} $
   that occurred at time $ t $ is recorded at the first poll time of source $ k $ that is later than
   $ t $.", the `polls.csv` description with "Apart from the gap across an outage, consecutive polls of
   a source within a shift are at most 160 seconds apart.", and "Every shift start and end and every
   outage start and end is a poll time of both sources, and there are no other polls during outages."
2. "polling of types 1 and 2" in the held-out structure sentence; event counts "between 7,400 and 13,200
   recorded faults, at most 1.33 times as many as the largest development dataset";
3. the tolerance values.

## 4. Measured facts

- Recorded faults: hidden 7,496–13,105; dev 8,590–9,932; largest hidden / largest dev = 1.320.
- Poll gaps within recorded windows: at most 159.99 s (stated: 160); every boundary is a poll; no poll
  inside an outage (checked on all 9 datasets).
- Profile: largest ratio within any one-hour window 2.33 (stated 2.4); whole shift 9.45.
- Kernel: c 3.5–14 s, γ 0.4–0.7 (stated 3–30, 0.4–0.9). Level: CV 1.534 (bound 1.6), one-minute
  correlation ≥ exp(−60/280) = 0.807 (bound 0.8).
- Regeneration in the verifier image: byte-identical; sha256(ground_truth.json) = `0be2053cf0c0…a68d264c`.
- Exit-path isolation check: ALL PASS.

## 5. Results (2026-10-20)

- **Calibration** (3 reps x 6 hidden sets): reference 18/18, 3/3 joint (0.078 / 0.102 / 0.096); MMPP
  comparator 18/18, 3/3 (0.079 / 0.121 / 0.119); jitter 6/18, 0/3 joint; redraw 5/18, 0/3; GPT-6 smoother
  0/36. Tolerances by rule (smallest 0.01 >= 1.25 x worst correct error): **0.10 / 0.16 / 0.15**. The rho
  worst (-0.10 / -0.12) is one hidden_1 replicate where both estimators agree (realisation, not bias).
- **Reference on the shipped hidden files**: worst 0.071 / 0.055 / 0.099.
- **Controls** (26, real verifier): all as expected; reference/comparator 1 (0/27 failed); jitter 0 (6),
  redraw 0 (5), poll 0 (13), mid 0 (13), smoother 1/1.5/2/6 min 0 (14/14/14/17); fixed_answer 0 (9);
  every exploit 0; isolation probes 1; no reward.json. symlink_truth from WSL.
- Exit-path isolation ALL PASS; regeneration byte-identical; offline probe passes with internet on;
  offline oracle check passes (116 s); Harbor oracle 1.0 / nop 0.0.
- `make_upload.py --check 393406` OK; `uploads/task-393406.zip` built (55 files, 0.83 MB).
- README: the dropped cyclic hidden_6 is described only here (not in the shipped README), so no shipped
  record shows a correct-method fit outside a tolerance (D3b).
- Not run (author's decision: credits/time): blind agent trials. **Open risk: pass5** (unproven).
- Author to do before upload: read/reword instruction.md if desired (facts in
  `instruction-facts-checklist.md`) and disclose the Claude-written sentences listed in section 3.

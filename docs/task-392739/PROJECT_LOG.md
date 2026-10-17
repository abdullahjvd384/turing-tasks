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

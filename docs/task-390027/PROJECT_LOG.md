# Project log — TB-Science task #390027 (`hawkes-shared-activity-branching`)

Turing eval platform, project "Terminal Bench Science". Built with Claude Code on 2026-10-15 as a
close variant of the approved task #381730 (`hawkes-branching-inference` v5, both pass5 models
failed), at the author's request ("highly similar to 381730, or slightly changed"). **No blind
agent trials were run** (author's decision: no credit left and no time); see §7 for the risk.

## 1. What is the same as #381730 v5

Everything that passed review and pass5 on #381730 is kept:

- framing: order-flow events of three related instruments, 20 trading sessions, recording outages;
- the stated model: linear three-type Hawkes, kernel `A[i][j] g_j(s)` with `g_j` the truncated
  Lomax / power law on [0, 600] s, zero intensity outside sessions, no triggering across nights;
- background = time-of-day shape (per instrument, the same every session) × a random activity
  level whose **form is not given** (in the data: a persistent Markov jump regime process, a fresh
  lognormal draw at each open and at Poisson switch times, mean dwell 7–20 min, log-sd 0.55–0.7);
- deliverable, CLI, output contract, six hidden datasets, tolerances 0.10 / 0.07 / 0.10, 600 s per
  run, 2 CPUs / 4096 MB, packages, verifier hardening (reward path, runner user, process kill).

## 2. What is new (the scientific change)

**The activity level is one market-wide level shared by all three instruments** (news and
liquidity regimes move related instruments together). The generator draws one regime path per
session and multiplies every instrument's shape by it. The instruction states the sharing (it
is verdict-changing, reviewer dimension A4) but, as in #381730, not the form of the process.

Why it adds difficulty: a model with an independent level per instrument, even a correct
*persistent* one, sees each instrument's events alone (~6 events per instrument per regime), so
it cannot track the common swings, and their co-movement across instruments is read as
**cross-excitation**. #381730's own reference (a hidden Markov level per instrument) and the
model the careful #381730 blind agent built (a log-Gaussian AR(1) level per instrument) both
fail here. So the task now has two cruxes: (1) the persistence of the level (as in #381730:
block models read it as self-excitation) and (2) its sharing across instruments.

Prototype (2026-10-15, one fit per hidden set, `.calib_tmp/t390027/proto.py`, not in git):

| hidden set | new reference Δρ | #381730 reference (level per instrument) Δρ | iid 15-min blocks Δρ | free 15-min levels Δρ | one level per session Δρ |
|---|---|---|---|---|---|
| 1 | −0.039 | +0.249 | +0.301 | −0.051 | +0.304 |
| 2 | −0.020 | +0.092 | | | |
| 3 | −0.025 | +0.100 | +0.210 | | |
| 4 | +0.013 | +0.383 | | | |
| 6 | | | +0.315 | +0.148 | +0.328 |

## 3. Files

- `tasks/task-390027/` = upload contents only. `tests/generate_data.py` is the master generator
  (new SPECS, seeds 211–213 dev and 301–306 hidden; `level_paths` draws one path per day).
- `solution/estimate.py`: #381730's EM with the forward–backward over **one chain per session**
  whose emission holds the events of all three instruments (the shared level), profile M-step
  with the shared level's exposure.
- `tests/test_state.py`: #381730's verifier with the 2026-10-15 isolation `_run` from #381775
  (stdin/stdout `DEVNULL`, stderr to a root-only file, output used only on exit status 0).
- `dev/task-390027/evidence/`: `controls.py` (+ `indep_core.py` = #381730 reference,
  `v4_core.py` = block models), `run_controls.py`, `calibrate.py`, `summarize_calibration.py`,
  `ship_evidence.py`. `dev/task-390027/provenance/dev_truth.json`: development truth.

## 4. instruction.md: edits to the author's #381730 text (Claude, minimal and factual; DISCLOSE)

The instruction is the author's #381730 v5 text. Claude changed only these sentences:

1. Paragraph 4, the activity level (the new fact):
   - before: "The activity level for each instrument changes randomly throughout each trading
     session, following an unspecified pattern. It is independent of event arrivals, other
     instruments, and other sessions, while its statistical behaviour is the same for all
     instruments and sessions within a dataset."
   - after: "The activity level is shared by all three instruments and changes randomly
     throughout each trading session, following an unspecified pattern. It is independent of
     event arrivals and other sessions, while its statistical behaviour is the same for all
     sessions within a dataset."
2. Execution paragraph: "2 CPUs and 4 GB of memory" → "2 CPUs and 4096 MB of memory" (the exact
   `memory_mb`, CLAUDE.md rule of 2026-10-15).
3. Execution paragraph: new sentence "A run counts only if the program exits with status 0."
   (Reference-Object Anti-Cheat isolation rule of 2026-10-15).
4. Execution paragraph: "between about 18,000 and 34,000 recorded events" → "between about
   17,000 and 32,000 recorded events" (facts in §5).

Everything else is verbatim. The author may rewrite the changed sentences in their own words
(the facts are in `docs/task-390027/instruction-facts-checklist.md`).

## 5. Measured facts behind the instruction

- Recorded events: hidden 17,894 / 17,894–31,583 (hidden_2 smallest, hidden_4 largest); dev
  19,162–22,058; largest hidden / largest dev = 1.43 ("up to about 1.5 times").
- Time-of-day shape: largest change within the first or last hour over all nine datasets 1.91×
  ("up to about a factor of 2"); whole session 10.6×.
- `sha256(tests/data/ground_truth.json)` = `218ea900…5e501` (generator output, numpy 1.26.4).

## 8. 2026-10-17: audit and port to the rules learned on #381730 / #382876 the same day

The upload from 2026-10-15/16 predated today's reviews. Found and fixed:

| # | Defect | Fix |
|---|---|---|
| 1 | `task.toml` old structure (rejected by script validation run #90721) | new `turing/` structure, exactly the six `[metadata]` keys |
| 2 | Dockerfiles `pip install -r ... &&`, no literal pytest pins, `test.sh` `$LOGS` literals | #381730's Dockerfiles and `test.sh`; `requirements.txt` removed |
| 3 | verifier: no process-group kill, no purge outside the workdir, network not enforced by tests | #381730's `tests/test_state.py` verbatim (scoring code was identical): `_stop`, `_purge_runner_state`, seccomp `_disable_network`, `test_graded_offline`, runner uid 59999 |
| 4 | instruction: "nothing is retained between runs", no disk cap, sandbox restrictions unstated, "independent of event arrivals" (check 6), endogenous fraction "share of recorded events" (two readings) | minimal AI edits, listed below |
| 5 | README Verification was `VERIFICATION_PLACEHOLDER`; no Identifiability paragraph; no shipped evidence | Verification written from the records; evidence shipped as .txt/.py/.json |
| 6 | identifiability never checked | `identifiability.py` (shared level: B = diag(Λ) + p(ω) G); 79 shifts, free kernels min 0.2 nats (hidden_3 isolated instrument, slow kernel); with kernel ranges min 0.5, median 4.6 |

**Instruction edits to disclose (Claude, minimal factual):**
1. "it is independent of event arrivals and of other sessions" → "it is exogenous (its path is not
   influenced by the events), it is independent across sessions".
2. "2 CPUs, and 4096 MB of memory." → "2 CPUs, 4096 MB of memory and 10240 MB of disk storage."
3. "; nothing is retained between runs." → ". During grading, creating any socket other than a local
   `AF_UNIX` or `AF_NETLINK` socket fails with a permission error, and so do `io_uring` and 32-bit
   system calls. After each run, all of its processes are stopped and every file it created, in the
   working directory, in `/tmp` or anywhere else, is deleted before the next run."
4. "the share of recorded events triggered by" → "the share of that instrument's recorded events that
   were triggered by".
5. "unknown $ c_j > 0 $ (in seconds) and $ \gamma_j > 0 $" → "unknown $ c_j $ (in seconds) and
   $ \gamma_j $", and the author's own #381730 sentence added after the "So A[i][j] ..." sentence:
   "The kernel parameters satisfy $ 1 \le c_j \le 10 $ seconds and $ 0.4 \le \gamma_j \le 0.9 $ for
   each instrument $ j \in \{0,1,2\} $." (generator: c in [1, 9], gamma in [0.4, 0.9]).

**Verified with the current verifier** (`dev/task-390027/evidence/runs.md`): isolation ALL PASS,
network block PASS, offline oracle check and byte-for-byte regeneration, oracle control 1 (26/26,
541 s), `needs_network`/`nop`/`crash_after_output` 0, Harbor nop 0. Not re-run (author: time):
positive variants, `lingering_process`, `state_carry`, negatives, Harbor oracle.

**Open risk: pass5.** No blind trials (author's decision). The task is #381730 plus a second crux
(the shared level); the per-instrument persistent models fail every calibration replicate.

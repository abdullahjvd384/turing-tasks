# Project log — TB-Science task #393448 (`batch-plant-alarm-lockout-cascades`)

Built with Claude Code on 2026-10-20 at the author's request: "a new mathematics task (applied mathematics,
formal mathematics, operations research or statistics), exceptionally challenging and research-level,
original, rigorous and objectively verifiable; follow every project and AR requirement (qualityChecks,
pass5RewardValidation); **no blind trials or other model trials** (credit limit, time); static review
instead; do not claim checks that were not run". Another session was building #393445 at the same time
(4 CPU cores shared): calibration and controls wait until the author frees the cores.

Metadata: `mathematical-sciences` / `statistics` / `point processes: self-exciting process inference under
non-paralysable dead time`; schema 1.4 new structure (`turing/batch-plant-alarm-lockout-cascades`).

## 1. Design choice

The difficulty core with the best pass5 record in this repo is kept: #381730's hidden persistent activity
level shared by the types (form not stated; both pass5 models failed #381730 and #390027; #392739 D3
hardening after GPT-6's pooled smoother) and the heavy-tailed truncated power-law kernel. The polled
times / lost codes of #393406/#393413 and the clock offsets of #393445 are NOT reused. The new layer:

**Re-annunciation lockout = non-paralysable dead time per type, with the suppressed events still
propagating.** A batch plant's alarm system suppresses a repeat alarm of the same type for a fixed
lockout after one has been recorded (ISA-18.2 practice against chattering alarms). The suppressed alarms
are real process events: they trigger later alarms of every type. Dead-time corrections are textbook for
Poisson counters; for a self-exciting process they are not: the lost events are latent parents.

Three ways to treat it, measured on the first prototype (dev_1 spec, lockouts 30/45/25 s):
- ignore the lockout: the enforced spacing reads as no self-excitation, diagonal of A fitted at 0.00
  (errors up to 0.30);
- mask (the dead-time correction of the likelihood: each type's own lockout windows removed from its
  observed time): fixes the missing self-pairs but not the lost parents; 15-18 % of recorded alarms
  have a suppressed parent, so their children are read as background or credited to the wrong alarm
  (A[2][2] 0.50 vs 0.32, f[0] 0.18 vs 0.32, kernel exponent pinned at its bound);
- impute (reference): the suppressed alarms of every lockout window are latent events, re-drawn by an
  independence Metropolis-Hastings move whose proposal is the window's conditional law (Ogata thinning
  given every other alarm, the parameters and a level path drawn by FFBS); the acceptance ratio is then
  the likelihood of everything else (later alarms, other types inside the window, compensators).
  Verified: with every parameter frozen at the truth the sampler reproduces the true suppressed counts
  and the realised fractions (f 0.313/0.395/0.367 vs 0.321/0.399/0.375).

## 2. Identification problem found and fixed (2026-10-20)

With per-type kernels g_j and long lockouts, the stochastic EM drifted from the truth (A[0][0] 0.30 ->
0.20, (c_0, gamma_0) 6/0.5 -> 17/0.9), also with a constant level and no outages, but not with the kernel
frozen at the truth (A[0][0] stayed at 0.27-0.28). Cause: a lockout hides every short same-type lag,
where the power law has most of its mass, so A_jj trades off against the shape of g_j. Shorter lockouts
(10-18 s) remove the ridge but weaken the crux (mask then misses by only 0.095 / 0.071). Fix tested next:
**one delay density shared by all triggering types** (stated), so that the cross-type pairs, which the
lockouts never hide, pin its shape.

**Shared kernel adopted (v1).** On the long-lockout dev_1 spec with one shared (c, gamma): reference from
the truth 0.058 / 0.051 (A / f), mask 0.133 / 0.122. The generator now draws every delay from one density
per dataset (stated in the instruction: "the same for every pair of types").

## 3. Speed and determinism

- `masses_j` inside the kernel optimiser dominated: replaced by per-iteration region offsets
  (`region_offsets`, `masses_off`).
- The lockout-window sweep dominated next (0.66 s per sweep): shifts are 16 h apart, beyond the 600-s
  support, so the sweep runs in parallel over shifts (`prange`), each shift seeded `seed + 7919 * shift`;
  two runs give byte-identical output.
- Schedule: 15 masked-likelihood warm-up iterations (plain EM on the recorded alarms drives every A_jj to
  0, because the lockouts hide all short same-type lags), then stochastic EM with 2 complete-data EM
  updates per sweep during the burn-in, 1 during averaging.

## 4. Prototype r0 (v1 specs, lockouts 20-60 s)

Reference: hidden_1 0.033 / 0.043, hidden_2 0.085 / 0.058 (rho +0.106), hidden_3 0.068 / 0.023,
hidden_4 0.072 / 0.024 (A / f). Off-diagonal entries within 0.03; the misses are the diagonal entries of
types whose lockout is 40-60 s with a short kernel (CDF(tau) ~ 0.8: A_jj is extrapolated from the 20 %
of the self-kernel beyond the lockout).

Exit-path isolation check in the verifier image: ALL PASS (ok, crash, no output, invalid JSON, timeout).

## 5. v2 specs (2026-10-20)

30 shifts (was 20) and lockouts 15-40 s (was 20-60): at most ~70 % of the self-kernel hidden by a lockout;
7,608-11,167 recorded alarms per hidden set (#393413 had 7,877-12,275), 11-18 % with a suppressed parent.

## 6. instruction.md provenance (DISCLOSE in the AI-assistance statement)

Derived from the author's #393413 instruction (itself derived from #393406) by substitution of domain terms
(alerts -> alarms, trading system -> batch plant's control system, trading sessions -> production shifts,
market-activity level -> process-disturbance level, alert-log outages -> alarm-historian outages, file and
column names `alarms.csv`, `shifts.csv`, `shift`, type labels). Sentences written or changed by Claude
(minimal, factual; the author may reword them):
1. removed: the polling, poll-gap, unmapped-code and `polls.csv` sentences of #393413 (no polling here);
2. new: the `lockouts.csv` sentence with the recording rule ("an alarm of type $ i $ that occurs at time
   $ t $ is recorded if and only if $ t $ lies in a shift and outside every outage and no alarm of type
   $ i $ was recorded in $ [t - \tau_i, t) $") and "Alarms that are not recorded do not start or extend a
   lockout, and the lockout of one type does not affect the other types.";
3. changed: the kernel sentence now states one delay density $ g $ "the same for every pair of types" with
   $ 3 \le c \le 30 $ and $ 0.4 \le \gamma \le 0.9 $ (was $ g_j $ per triggering type);
4. changed: "in the true alarm times, recorded or not"; the outage sentence became "Alarms that occur during
   an outage or are suppressed by a lockout are not recorded, but they may trigger later alarms of every
   type.";
5. changed: endogenous-fraction clause ("whether that triggering alarm was recorded or not");
6. changed numbers: shape ratio 2.1 within one hour (measured 2.003); hidden-set sentence ("same format,
   shift hours, three types, recording rule, and 30 shifts", "Their lockouts are between 15 and 40
   seconds", counts and ratio); the tolerance values.

## 7. v3 lockout assignment (2026-10-20)

v2 prototype: hidden_2 A[2][2] +0.088 (c = 4, gamma = 0.45, 35-s lockout), hidden_1 0.051 / 0.043. Beyond the
lockout the only direct evidence of self-excitation is the kernel tail, and a heavy tail at 35-600 s
overlaps the level's regime persistence, so a long lockout on a strongly self-exciting type is weakly
identified. Rule (v3): types with A_jj >= 0.25 get 15-25 s lockouts; 30-40 s only for weakly self-exciting
types, several of them with strong cross-excitation (hidden_4 and hidden_6: type 1 -> type 0 at 0.20 /
0.26), where the suppressed alarms parent many recorded alarms of other types. Recorded alarms per hidden
set 8,615-11,131 (dev 9,333-11,010).

v3 prototype r0 (`dev/.../logs/proto_v3.*`): reference hidden_1-4, 6: 0.042 / 0.043 / 0.029 / 0.038 / 0.062 (A),
f <= 0.074; masked shortcut 0.119-0.200 (A), rho +0.177..+0.258 on all six sets: it credits the children of the
suppressed alarms to the alarm that opened the lockout, so the diagonal is overestimated (hidden_1 A[2][2]
+0.20, A[0][0] +0.14).

## 8. Review-rule ports (#393445 Task Data Validation AR, 2026-10-20)

- `_run`: the inputs go to a separate root-owned directory (`bpalarmdata_*`), the working directory stays
  empty; control `empty_workdir` (expected 1).
- `_contract`: output parsed with `parse_float=decimal.Decimal`, ranges checked on the exact written values;
  control `negative_zero` (expected 0).
- Noticed (not our task, reported to the author): #393445's `_probe` calls `shutil.rmtree(data, ...)` in a
  `finally` where `data` is undefined (NameError in the offline / allowlist probes).

## 9. Window-sweep cache

The acceptance ratio recomputed every affected alarm's full excitation; now each alarm's excitation is
cached at the start of the sweep and updated by the window's old/new contribution on acceptance (exact,
not an approximation). Frozen-truth validation repeated on v3 dev_1: imputed suppressed counts ~2,200 /
2,430 / 1,700 vs true 2,301 / 2,440 / 1,655; fractions 0.33 / 0.40 / 0.396 vs 0.35 / 0.422 / 0.411 (the
~0.02 shortfall is the outage alarms, whose children the model reads as background; not imputed).

## 10. Final calibration and checks (2026-10-20)

- Calibration (3 replicates x 6 hidden sets, `dev/.../evidence/calibration_runs.jsonl`, table in
  `calibration_table.md`): reference 18/18, 3/3 joint (0.076 / 0.097 / 0.101); MMPP comparator 18/18, 3/3 joint
  (0.084 / 0.058 / 0.077). Rule tolerances: A 1.25 x 0.0838 -> 0.11, rho 1.25 x 0.0973 -> 0.13, f 1.25 x 0.1014
  -> 0.13. Shortcuts, joint passes 0/3 each: mask 1/18 sets (0.301 / 0.296 / 0.094), session level 0/18, mask +
  session 0/18 (errors add: 0.603 / 0.910 / 0.543), ignore 0/18, GPT-6 smoother 1 and 1.5 min 0/18 each.
- Reference on the shipped hidden sets: worst 0.074 / 0.077 / 0.072.
- Bug found by the session-level control: the level log-sd estimate collapsed to 0 (one level per shift) ->
  division by zero -> NaN -> infinite thinning loop. Fixes: log-sd floored at 0.05; a proposal with a
  non-finite intensity bound (or > 20,000 thinning steps) keeps the old content. Reference output unchanged
  (byte-identical on dev_1). The oracle and mmpp controls were graded before the fix; Harbor's oracle run used
  the final code.
- Docker: buildx hung calling Windows git.exe through WSL interop when two streams built at once; stream B
  restarted with SKIP_BUILD=1; harbor.sh strips /mnt/c from PATH.
- Harbor (final code): oracle 1.0, 0 exceptions, 25 min 16 s; nop 0.0.
- Isolation check ALL PASS; regeneration byte-identical (sha256 3319f234...257e23e4).
- Not run (author's decision): blind agent trials / any model trials. Open risk: pass5 unproven.

## 11. Final instruction edits (static review, 2026-10-20; disclose with section 6)

7. recording rule boundary: "no other alarm of type $ i $ was recorded at a time in $ (t - \tau_i, t] $" (was
   $ [t - \tau_i, t) $; the generator records an alarm whose gap to the last recorded same-type alarm is >= tau,
   and with millisecond times and whole-second lockouts an exact tie is possible);
8. "in the true alarm times" (", recorded or not" dropped) and "Alarms that occur during an outage or are
   suppressed by a lockout still trigger later alarms of every type." (the "are not recorded" half restated
   the recording rule: Writing quality check 1).

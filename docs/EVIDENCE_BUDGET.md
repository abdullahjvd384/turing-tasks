# Evidence budget: what to ship, what to stop doing (audit of 2026-10-24)

Question from the author: our tasks spend hours on control runs, Harbor runs and long READMEs. Do the approved
tasks in the official repository ship such results? If not, stop producing them.

Method: every approved task in `harbor-framework/terminal-bench-science` (71 tasks, git tree API, 2026-10-24) was
indexed (all files) and its README downloaded. Script, raw data and per-task rows: `dev/shared/repo_audit/`
(`audit.py`, `index.json`, `audit_rows.json`, `readmes/`). The Turing rubrics in `docs/resources/` were searched
for every rule on controls, calibration, oracle runs and evidence (`dev/shared/repo_audit/rubric_extract.txt`).

## 1. What the official approved tasks ship

| Item | Tasks (of 71) |
|---|---|
| README with the three sections Difficulty / Reference solution / Verification | 71 |
| README length | median 36 lines (quartiles 36-42); only 6 tasks exceed 100 lines |
| README mentions calibration of tolerances (usually one sentence) | 45 |
| README mentions baselines / naive methods failing (usually one sentence) | 35 |
| README mentions controls | 24 |
| README has a table of baselines / controls | 12 |
| README reports model-trial results | 11 |
| README mentions identifiability | 4 |
| `authoring/evidence/` folder (median 5 files: JSON results + Python scripts) | 36 |
| control / baseline / exploit result files | 8 |
| calibration result files | 13 |
| identifiability files | 2 |
| an independent correct method / witness | 11 |
| Harbor oracle-run or agent-trial records | 2 (rbc-temperature-inference, localized-sspd-solver) |

Typical official Verification section: one paragraph of 140-750 words stating the hidden inputs, the checks, the
isolation, and one sentence on controls ("baseline and support-only controls fail 130 and 92 gates"). The reference
task koopman-mfg-id ships `baseline_comparison.py` + `baseline_metrics.json` and one identifiability script.

**Conclusion 1:** long READMEs, verifier-run tables of 30 controls, multi-run Harbor records and trial logs are NOT
the official standard. Most approved tasks ship a 36-line README and a handful of scripts + JSON.

## 2. What OUR reviewers check (Turing rubric + rejections) — this is the binding standard

The Turing pipeline does not copy the official repo's review. Its Data Quality rubric (v0.9,
`docs/resources/[Terminal-Bench-Science] Data Quality.docx`) **removed the README dimensions** ("README dimensions
(Scaffold, Content, Boundaries) removed. The tolerance-derivation record they carried moves to authoring —
Evidence") but **requires an evidence record** (section 28, here `solution/evidence/` since `authoring/` cannot be
uploaded):
- control logs for nop, a constant artifact, a permuted artifact, an identity artifact where possible, the strongest
  non-scientific baseline the author can write in about 30 minutes, the positive variants, and the tolerance probes
  (an independent correct method; a scientifically wrong answer): "the artifact or the script that produced it,
  the verifier output, and the reward";
- a calibration record for every tolerance (its derivation with numbers, and the independent truth source);
- at least three closed exploits (section 25);
- reproducibility sweeps (five oracle runs, cross-sandbox oracle, five verifier determinism runs, reference
  timing). No task of ours has shipped these and none was rejected for it; the platform runs the oracle itself.

Our own rejections added (CLAUDE.md, each traced to a failed review): crux-omitting controls must score 0 (AR
2026-10-11), an independent correct method scored passing in the real-verifier table (#392739), isolation probes
(`crash_after_output`, `state_carry`, `empty_workdir`; #381730 L2), the package-allowlist controls (#392871), an
Identifiability paragraph (#381775 post-eval), profile-likelihood evidence per hidden file (#392871 Test Accuracy).
`tools/make_upload.py` enforces the README items.

**Conclusion 2:** controls and calibration records ARE required by our reviewers, so they cannot be dropped. What
can be dropped is the expensive WAY we produce them and the long prose.

## 3. Rules from now on (fast path)

1. **README in the official style:** the three sections, about 40-90 lines. Keep only what `make_upload.py` and the
   reviewers check: the tolerances (equal to the `TOL_*` constants) with their one-line rule, an Identifiability
   paragraph, and a compact controls table (one row per control, including the `independent` comparator row). Put
   every long record in `solution/evidence/*.txt|json` and cite it by name.
2. **Correct alternatives always run LIVE in the real verifier** (L2 review of #393474, 2026-11-07, Correctness 1: "validated
   using stored-output replay, so their successful execution under the actual verifier conditions remains unverified").
   They must fit the task's per-run limit. The rest of this item applies to negative controls only.
   **Negative science controls by replay, not live.** Compute each shortcut's estimates ONCE outside the verifier (all cores,
   reusing design-sweep results whenever the code is unchanged), store them keyed by dataset fingerprint, and grade
   them in the real verifier image with a replay program that writes the stored answer (as the exploit controls
   already do with `oracle_answers.json`). That gives "the script that produced it, the verifier output, and the
   reward" in about a minute per control instead of 5 x (fit time). Say so in the README ("estimates computed by
   `controls.py`, graded by the verifier image through replay"). Run LIVE in the verifier only what depends on
   execution: the reference (oracle), the isolation probes, the exploit and contract controls; they are cheap
   except the reference.
3. **Minimal control set:** nop, constant (fixed answer), permuted (another dataset's correct answer), the
   contract/exploit set required by `make_upload.py`, the three isolation probes, ONE control per claimed crux, the
   strongest generic baseline / smoother at two widths, the independent comparator. Drop informational variants.
4. **No local Harbor runs, no model trials** (the platform runs oracle + nop; trials: author's standing rule).
   README says "Not run (time): local Harbor runs; Not run: trials".
5. **Calibration (author's decision 2026-10-24, memory `evidence-scope-public-readmes`):** skip fresh-seed replicates
   and per-file profile-likelihood scans by default; the calibration record is then the two correct estimators on
   the shipped files plus a stated tolerance rule. Risk to weigh: #392871 failed post-eval Test Accuracy twice where
   only profile evidence could answer; for a task whose hidden files are weakly identified (likelihood flat in the
   scored quantity), run the cheap version (two held points at truth +- tolerance per file).
6. **Never run two Docker launches of the same stream.** Background jobs started inside one `wsl.exe` call keep
   running after that call returns errors; check `pgrep -f run_controls.py` before relaunching (2026-10-24: a
   duplicate launch doubled the load for an hour).

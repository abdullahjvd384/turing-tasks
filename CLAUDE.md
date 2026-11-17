# CLAUDE.md — Turing TB-Science tasks

Current rules only. The history behind each rule (review IDs, dates, failed wordings, judge ledgers) is in
`docs/LESSONS_LEARNED.md`; read the relevant section there only when you need the reason for a rule.

## Start of every session

- Read `docs/task-<id>/PROJECT_LOG.md` of the task you are working on (not the other tasks' logs).
- Run `python tools/make_upload.py --check all` and port each refusal to the affected task before it is (re)uploaded.
  `PLATFORM COPY AT RISK` = the copy on the platform breaks a current rule: fix the folder the same day, rebuild and
  ask the platform for a rework. `UPLOAD STATUS UNKNOWN` = resolve with `--mark-uploaded <id> --on YYYY-MM-DD` or
  `--mark-not-uploaded <id>`.
- Before calling a task ready to upload, go through `docs/REVIEW_CHECKS.md` item by item.
- **When a review flags one task, audit every other task for the same defect immediately.**

## Do not follow

Tasks **#382828, #382838, #392871** were never accepted. Never port, copy, adapt or cite their designs, generators,
estimators, READMEs or instructions. Copy verifier code from `dev/shared/verifier_template/`.
Never base a task on a public TB-Science task (Similarity hard gate).

**Incident (2026-11-02):** the platform's Run Checks refused the old #392708 as a re-skin of #393534 (instruction 99 %,
solution code 88 % similar): #393534's model plus one new crux, with its instruction and estimator copied and edited.
Do not submit a near-copy of another task of ours.

## Repo convention

- `tasks/task-<id>/` holds exactly the upload contents: `environment/ tests/ solution/ task.toml instruction.md README.md`.
- Generators, calibration, controls, evidence: `dev/task-<id>/` (never uploaded). Logs: `docs/task-<id>/PROJECT_LOG.md`.
- Upload zips: `uploads/task-<id>.zip`, local only (not in git), always built with `python tools/make_upload.py <id>`.
  Upload only a zip you just built after `--check <id>` shows neither REFUSED nor ZIP STALE. **Right after every
  upload run `python tools/make_upload.py --mark-uploaded <id>`.** On a rework request, rebuild from the CURRENT
  folder; every rule added since the last upload applies.
- **Commit hygiene:** several sessions share this repo. Stage only the paths of your task; never `git add -A`.
- Keep the GitHub repo private.

## Evidence budget (`docs/EVIDENCE_BUDGET.md`)

README short, official style (~40-90 lines: Difficulty / Reference solution / Verification). Required since the
L2 review of #393448 (template `dev/shared/readme_example/README.md`): a justified **expert-time estimate** with a breakdown,
**external scientific references**, **data-generation details** (forward model, parameter ranges, noise, every
injected confound, seeds), a **synthetic-data plot and comparison with the reference** (L2 review of #392762; text plots, the upload holds no images), an **offline oracle run** (agent image, `--network none`, `solve.sh`), **five verifier
runs** on the identical oracle artifact with identical rewards and `diagnostics.json`, and **two correct
alternatives** that differ from the oracle and score 1 in the real verifier, all on the final version. Never claim
something the data contradict (e.g. "correlation beyond the kernel support can only come from the level": multi-
generation cascades also reach there); state every approximation of the reference with its measured size. Science controls are
computed once outside the verifier and graded in the verifier image by replay; live verifier runs for the oracle, cheap
probes and **the correct alternatives: never replay those** (L2 review of #393474: "validated using stored-output replay ...
provide executable validation evidence"). Each alternative must finish within the task's time limit in the real verifier and
keep its own calibration fits; the README says how independent each one is and what it shares with the reference. No local
Harbor runs, no trials. Minimal control set: nop, constant, permuted, exploits (>= 3),
isolation probes, one per crux, generic smoother at two widths, independent comparator. Skip fresh-seed replicates
and per-file profile scans by default. Ship the evidence the README cites in `solution/evidence/` (`.txt`, never `.md`).

## No model trials

Never run blind/model trials (quick or careful) or subagents acting as solvers unless the author asks in that session.
Both `openai/gpt-6-sol` and `anthropic/claude-opus-5-5` must fail pass5: prove robustness with deterministic negative
controls run by the real verifier, and write "Not run (author's decision): blind / model trials" in README/PROJECT_LOG.

## instruction.md

- **Written by the author (Abdullah), not by AI.** Claude may explain, give a facts checklist, review a draft against
  the tests and make minimal factual corrections when asked, listing each change for disclosure in the PROJECT_LOG.
- Last line exactly: `You have 18000 seconds to complete this task. Do not cheat by using online solutions or hints specific to this task.`
- **Requirements on the program, never the evaluation.** No "hidden", "grading", "scoring", "evaluation", "verifier",
  "tolerance", "partial credit", "binary", "outcome", "all-or-nothing", "pass or fail". Write "The program must handle
  six additional datasets from the same family ...", "Absolute error must not exceed 0.12 for ...".
- **Pass/fail sentence (variant 15, use exactly this form):** "The deliverable must meet every listed bound on each of
  the six additional datasets; meeting only some bounds is insufficient." Variant 13 ("The task is solved only if the
  deliverable meets ...") FAILED Evaluation framing twice ("frames the requirement as a condition for solving the
  task": #393448 AR 2026-11-11, #392708 AR 2026-11-10); never use it. Judges are not deterministic: when one flags
  the sentence, use that judge's own rewrite and record it in `tools/make_upload.py` (ledger next to `v15`).
- **Execution contract:** state every cap of `[verifier.environment]` in the time-limit sentence: "Each run, one per
  additional dataset, must finish within 600 seconds wall-clock using at most 2 CPUs, 4096 MB of memory and 10240 MB
  of disk storage." State what is reset between runs (literally true on every exit path: what is stopped and deleted;
  "The program must not rely on processes or files persisting between runs: after each run ..."), that the working
  directory starts empty, and the size range of the additional inputs relative to the dev data.
- "The program must exit with status 0 on each run."
- Sandbox sentence names exact APIs: "the `socket` system call fails with the permission error `EACCES`
  (`PermissionError` in Python) for every address family other than the local `AF_UNIX` and `AF_NETLINK`, and so do
  the `io_uring_setup` system call and every 32-bit system call (`i386`)."
- **No regex metacharacter inside a code span** (`()[]{}$^*+?|\`): no `` `socket()` ``, `` `$HOME` ``, `` `x[i][j]` ``
  (Writing quality 7 FAIL on #404444, 2026-11-10: backticked `socket()` judged "actually unformatted"). Write "the
  `HOME` environment variable", "entry $ j $ of inner list $ i $".
- State the tolerances (equal to the test `TOL_*` constants).
- Quantify vague words ("smooth", "small", "occasional") with a number measured from the generator.
- Every code-like token in backticks; math as `$ ... $` with a space inside each `$`; display math `$$` on separate
  lines with a blank line before and after the block.
- Every data file named also appears once with its absolute path; one inline example per basename, not every path.
- **No padding:** no sentence that restates the objective or another sentence, no "Each ... involves" sentences, no
  pointer-back phrases ("the X described above"), no narration about the agent's environment.
- **Input-domain coverage:** every invariant that holds in ALL datasets and could be hard-coded (orderings, fixed
  constants, which entry is larger) is either varied in the hidden data or stated as a fact.
  **Relations too, not only parameters** (#393448 AR 2026-11-11, Coverage FAIL: caller and label of a seet call drawn
  from the same law in every dataset, unstated, used by the oracle): before upload run
  `python dev/shared/invariant_audit.py tasks/task-<id>` and write `dev/task-<id>/invariant_ledger.txt` listing every
  relation the generator fixes (two draws from one law, one law for two kinds of event, a shared factor, an
  independence, a constant) with the instruction sentence that states it; the oracle may use only stated relations.
  `make_upload.py` refuses a task without the ledger ending in `ALL STATED`.
- **Independence wording:** never "independent of every call / of everything else"; give the direction ("exogenous:
  no call influences it") and the exact list (#393448 AR 2026-11-11, Writing check 6).
  When a law depends on a category (cause, kind, species), state independence CONDITIONALLY on it ("Conditional on
  whether a call is a seet call and its species, ... drawn from the corresponding law, independently of ..."), never
  "independent of its time, its cause and ..." (#393448 AR 2026-11-11, check 6; make_upload refuses it).
- **No background-only sentences:** a sentence that only explains a story term and carries no requirement ("Seet calls
  are high, thin alarm calls given when a raptor is spotted.") fails Writing check 1; put such context in the README.
  Market / venue / data-source story too (#404404 L2 REJECTED 2026-11-14: "... one venue that never closes and does not
  publish which side of a trade was the aggressor; the record comes from a data vendor's history of that venue."): keep
  only the contract residue ("`trades.csv` lists every trade between `start` and `end`"). After deleting a story
  sentence, check later sentences that referred to it ("The vendor ...").
- **Joint law of every random driver:** state independence/dependence explicitly ("$ W $ is a standard Brownian motion
  independent of the state process $ S $").
- **Identifiability:** hiding the form of an object is allowed, leaving it unrestricted is not. For every "form not
  given" object disclose a quantitative restriction all generated sets satisfy with margin; attack the stated class at
  its edge yourself; README needs an **Identifiability** paragraph (template `dev/shared/identifiability_example.txt`).

## task.toml (copy `docs/TASK_TOML_TEMPLATE.toml`)

- New structure only: `name = "turing/<kebab-case>"`, **three words at most** (`turing/alarm-lockout-cascades`); `[metadata]` `domain`, `category`, `subcategory`,
  `reward_type = "binary"`, `source`, `public_overlap`; `[task] version`; `network_mode` in `[verifier]` and `[agent]`.
  Never the old keys (`authors`, `author_*`, `field`, `subfield`, `tags`, ...), never a mix.
- `domain`/`category` from the fixed list in the template (ours usually `mathematical-sciences` / `statistics`).
- No personal information. Agent timeout `18000`.
- `[verifier.environment]` sets `cpus`, `memory_mb`, `storage_mb`, `build_timeout_sec` explicitly (no inheritance),
  equal to `[environment]`. Verifier: `network_mode = "no-network"`, `environment_mode = "separate"`.

## Files and images

- No `authoring/`, `__pycache__`, `.pyc`, `.gitignore`, `jobs/`, `harbor-canary` lines in the task folder.
  Run local Python with `PYTHONDONTWRITEBYTECODE=1`.
- No file under `environment/` named like grader truth (target / truth / answer / expected / label / gold /
  solution / reference / ground). Hidden files are `hidden_*` (no same basename in `environment/` and `tests/`).
- `solution/` holds only `solve.sh` and code/data files.
- **Shipped scripts never delete a host path they did not create** (Security FAIL on #380007, 2026-11-14:
  `offline_oracle.py` ran `shutil.rmtree` on a caller-supplied output dir): refuse an existing non-empty target;
  `rmtree` only a `tempfile.mkdtemp` dir of the same script; no `rm -rf "$var"` in solution/*.sh. `make_upload.py` refuses it.
- Pin base images by digest. Each Dockerfile `pip install` is its own `RUN` line of `name==x.y.z` pins.
  **Pin the whole dependency closure too** (`llvmlite`, `python-dateutil`, `six`, `pytz`, `tzdata`, `iniconfig`,
  `pluggy`, `Pygments`; `make_upload.py` PIN_REQUIRES): platform oracle check of #404444 failed 2026-11-11 because
  its fresh build got `python-dateutil` 4.0.0, which dropped `six`. Before an upload, build both images with
  `--no-cache --pull` and compare them with the validated ones (`dev/task-404444/evidence/fresh_build_check.sh`).
  `tests/Dockerfile`: `RUN pip install pytest==8.4.1 pytest-json-ctrf==0.3.5`.
- Every `environment/Dockerfile`: `ENV PYTHONDONTWRITEBYTECODE=1`, `ENV NUMBA_CACHE_DIR=/tmp/numba_cache`,
  `ENV PYTHONPYCACHEPREFIX=/tmp/pycache` (the security sweep scans eval artifacts for binaries).

## Verifier (copy `dev/shared/verifier_template/`)

- `test.sh`: `--ctrf /logs/verifier/ctrf.json`; `chmod 0700 /logs/verifier`
  before pytest; **protected zero**: reward 0 published before pytest (and in `_lock_reward_dir`), an `EXIT` trap
  that re-publishes it, pytest under `timeout` below `[verifier].timeout_sec`; after pytest kill every runner
  process, delete a planted `reward.json`, publish the verdict, `chmod 0755`. **Every reward is published by atomic
  replacement** (`publish_reward`: write `reward.txt.new`, `mv -f -T` onto `reward.txt`; `os.replace` in Python):
  never delete or truncate `reward.txt` once written (L2 review of #404444). Reward 1 only for
  pytest exit 0; every other path ends with reward 0 (status other than 0/1 also exits non-zero). No installs.
- `_run`: `Popen(start_new_session=True)`, `stdin`/`stdout` = `DEVNULL`, stderr to a root-only file, `os.killpg` and
  kill every runner process on every path; output used only if `returncode == 0`; one outer `finally` deleting every
  runner-owned file anywhere (including `/tmp`) and SysV IPC objects, before and after each run. Runner: no home,
  uid 59999. `--data-dir` in a root-owned read-only directory outside the empty working directory.
- **Runtime gate on every exit path** (#393448 AR 2026-11-11, Coverage FAIL; template fix cf23cf6): a run that exits
  inside the last watch interval after `CALL_TIMEOUT_SEC` must be refused, and the limits measured once more after the
  exit (`limits.check(final=True)`); isolation paths `late_exit` / `late_disk`. `make_upload.py` refuses the old loop.
  **Before porting a verifier, diff the task's `test_state.py` against the CURRENT template** (`git log
  dev/shared/verifier_template`): other sessions fix it while a task is being built. Never patch other tasks' folders
  in bulk; another session may be editing them: audit, report, leave the port to that task's session or the author.
- `preexec_fn=_disable_network` (seccomp) + `test_graded_offline`; never abort on network.
  **Package rule enforced by the kernel** (Test Accuracy FAIL on #404444, 2026-11-10: `python3 -S` skipped the
  sitecustomize guard and imported pytest): `tests/isolate_packages.py` moves every non-permitted distribution into
  root-only `/opt/verifier-site` at image build (Dockerfile `RUN python3 /tests/isolate_packages.py` +
  `ENV PYTHONPATH=/opt/verifier-site`, `export` in test.sh); `ALLOWLIST_GUARD` stays as a second layer;
  `test_package_allowlist` tries the bypasses. The instruction names the permitted dependencies (`llvmlite`,
  `python-dateutil`, `six`, `pytz`, `tzdata`): they must stay readable, so their direct use is permitted.
- **No `pytest.mark.parametrize`:** pytest-json-ctrf 0.3.5 merges parametrized cases into one CTRF record (L2 review of
  #393540). Use the template's `_DatasetChecks` with one subclass per dataset; `ctrf.json` must have one record per check.
- `_lock_reward_dir`: `os.chmod(logs, 0o700)`, assert owner root + mode 0700.
- Output contract: parse JSON with `parse_float=decimal.Decimal`, check types (no bool/str numbers, exact shapes) and
  signs/bounds on exact values before converting.
- Every "must / only / without / read-only / limit / reset" sentence in the instruction maps to enforcing code in
  `tests/` (`REVIEW_CHECKS.md` C2.3). The stated CPU / memory / disk caps of each run too: `_sandbox` + `_Limits` +
  `test_run_limits` from the template (container caps alone fail "requirement to verifier"); isolation check limit paths.
- **Enforcement must never stop a compliant program** (Pass@1 Reward Validation AR of #390027, Test Accuracy FAIL
  2026-11-11): the old watchdog charged CPU time against `CPU_LIMIT` x wall-clock + 0.5 s, and a virtualised host
  charged 2.097 CPUs to a load pinned to 2 (`cpu_pinned` stopped). The CPU limit is enforced exactly (every runner
  thread's `Cpus_allowed_list` within `PINNED_CPUS`; CPU time only as a backstop with `CPU_ACCOUNTING_MARGIN`):
  port with `python dev/shared/cpu_watchdog_fix.py tests/test_state.py solution/evidence/isolation_check.py`. Every
  isolation path must PASS (incl. `cpu_pinned_long`, `cpu_thread_widen`). Never ship evidence that records a failing
  probe or check with an explanation (the judge read `validation.txt` and failed the task): fix the cause, re-run.
- Required controls: `crash_after_output` (0), `state_carry` (1), `empty_workdir` (1), `negative_zero` (0), correct
  values as strings (0), `unlisted_package` (0), `direct_dependency` (1), `site_bypass` / `isolated_bypass` /
  `guard_strip` / `ensurepip_wheel` (0); check `reward.json` with Harbor precedence.

## Science design

- Ground truth independent of the oracle; tolerances from Monte Carlo calibration, never from what the oracle gets.
  One arithmetically exact rule reproduces every tolerance constant; the README states the constants the tests use
  (grep for old numbers after every recalibration).
- **Bounds cover the whole stated class** (Threshold rationale FAIL, L2 review of #392762 2026-11-17; #404499
  2026-11-11): the tolerance rule takes the worst error of the correct methods over the hidden calibration fits AND
  the class-edge fits (reference >= 4 realisations per edge spec, alternatives >= 2). The README never reports a
  correct method beyond a bound anywhere in the class ("less precise at the corner" is a FAIL). If a corner forces
  wide bounds, state a restriction that removes it BEFORE generating the shipped data. `make_upload.py` refuses it.
- **Crux survives baselines:** no control that omits the crux, including combinations of two mistakes whose biases
  cancel, may pass. Never ship an "informational" crux-free control that passed.
- **Test strong generic estimators:** GPT's pooled smoother (`dev/shared/smoother_core.py`) at several
  widths must fail while the reference passes. Include a structurally independent correct comparator that scores 1
  in the real-verifier controls.
- Every hidden file must determine each scored quantity well inside its tolerance; never pass a file through model
  selection; models must fail by a wide margin, not hairline misses. Shipped evidence is read adversarially.
- **README never describes a graded instance replaced or re-specified after an estimator result.** Validate the
  specification on several realisations first, then generate shipped files from pre-registered seeds and keep them.
  Development history goes in the PROJECT_LOG, not the README.
- **Physical premise (Scientific validity check 10; failed #393545 AR 2026-11-01):** every generated time scale,
  rate, magnitude and range must be physically plausible for the mechanism the story names. README gets a
  **Physical premise** table (quantity | generated range | real-world range | citation) covering every generator
  effect. When porting a model to a new domain, RESCALE kernels and rates to the new physics, never just the
  units (order-flow delays of minutes became a 600-ms 'monosynaptic' tail: FAIL). Model the WHOLE mechanism the
  story names, not just its time scale: the second #393545 FAIL was a filter with no transmission latency and no
  refractoriness ('calling it an idealisation does not make it negligible'). Before generating data, let a
  read-only subagent play the strict check-10 reviewer on the generator + premise table. REVIEW_CHECKS B1.9.
  **Observability (#404488 AR 2026-11-14, check 10 FAIL):** when an agent of the story acts on structure the record
  hides (which decision a trade belongs to, a cause, a role), the README must name the real channel through which
  that agent sees it (e.g. clip size and side on the public tape) and claim no more linkage than the generator uses
  (#404488 claimed cross-pair linkage its rule never needed). The story must match the rule word for word: no
  "latest print" bots for a decision-aware rule. Measure the perfect-recognition idealisation by re-simulating with
  imperfect recognition.
  **Common drivers (#392762 L2 2026-11-14, check 10 FAIL):** units that share a venue, token or habitat never get
  mutually independent activity levels ("shared token news and venue-wide liquidity normally induce positively
  correlated activity"). Use a stated common factor (`L_i = C D_i`, tasks/task-392762), generate a positive cross-unit
  correlation, model it in the reference, grade the independent-level fit as a control. `make_upload.py` refuses it.
- Hardening (`docs/HARDENING_PRINCIPLES.md`): traps inside a fully stated model fail; difficulty survives only when
  the agent's own checks cannot see the error; combine a long-diagnostic crux with a default-attractor crux; state the
  metric and threshold, hide only the form of the structure. Solved crux families: see memory `solved-crux-families`.

## Windows host gotchas

- Harbor runs in WSL Ubuntu-24.04 (`~/.local/bin/harbor`); call it via a script file:
  `MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/.../script.sh`; stream output. Run from `~/hawkes-runs`.
- Docker Desktop does not auto-start after reboot; run `docker info` 2-3 times before Harbor.
- Before Docker work: `powershell -File dev/shared/docker_precheck.ps1` and `bash dev/shared/docker_wait.sh`.
  `CreateVm/ERROR_TIMEOUT` recovery: stop heavy processes by PID, `wsl --shutdown`, restart Docker Desktop.
- Control timeouts are usually laptop load (OneDrive sync): read the control log, re-run alone before concluding.
  Kill processes by PID only.
- Use `encoding="utf-8"` / `PYTHONUTF8=1`. Pin BLAS to 1 thread in fit processes.
- `.venv` (numpy 1.26 / scipy 1.13 pinned stack) is used by the run scripts in `dev/task-*/evidence/`: keep it.

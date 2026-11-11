Verifier template: copy these files into tasks/task-<id>/tests/ and adapt names, keys and the output contract only.

Copied on 2026-10-31 from tasks/task-393534/tests/ (vocal-response-cascades v1.1: passed every platform check, both
pass5 models failed). Kept here so the template survives when finished tasks are removed from the repo.
It carries every current verifier rule of CLAUDE.md: root-only reward directory, protected zero with an EXIT trap,
pytest under timeout, Popen/DEVNULL _run with process-group kill, seccomp network block, ALLOWLIST_GUARD, Decimal
output contract.
2026-11-01: per-run resource limits enforced in test_state.py (auto review of #394683 / #392708: "per-run CPU,
memory and disk limits are stated but not enforced"): _sandbox (pin to CPU_LIMIT CPUs, hard RLIMIT_FSIZE,
oom_score_adj 1000, then the network filter) as preexec_fn of every runner launch; _Limits watchdog in _run (CPU time
per 5-s window, PSS of all runner processes, runner-owned bytes incl. deleted-open files); test_run_limits. Set
CPU_LIMIT / MEMORY_LIMIT_MB / DISK_LIMIT_MB to the instruction's numbers. Tested by the limit paths of
tasks/task-394683/solution/evidence/isolation_check.py (ALL PASS). _sandbox must call prctl(PR_SET_DUMPABLE, 1) before
writing oom_score_adj (the child is non-dumpable after the uid switch until exec). When a rule changes, update this template too (python tools/make_upload.py --check all).
2026-11-07: no parametrized tests (L2 review of #393540: "the CTRF files aggregate 27 collected pytest cases into seven
records"). pytest-json-ctrf 0.3.5 cuts node ids at "[" and merges parametrized cases as retries. The per-dataset checks
live in _DatasetChecks with one subclass per dataset (TestHidden1 ...), so ctrf.json has one record per check. Adapt the
subclass list to the number of datasets; the assert under the classes fails collection (reward 0) if one is missing.
The session-bound comment in test.sh now counts the limits probe (worst case 4320 s, bound 4800 s).
2026-11-07: when porting, ADAPT THE FILE LIST IN _run (`for name in ("calls.csv", "record.csv")`) to the task's own data files. #392762's first
port kept the template's names: every estimator run failed with FileNotFoundError, and every control scored 0 in 8 s with 4 checks. Run one control and
read the result before trusting a batch. Also: the duplicate-key docstring in _no_duplicate_keys and the keys in _diagnostics_file.
2026-11-10: every reward is published by atomic replacement (L2 review of #404444: "deletes reward.txt before rewriting it,
creating a narrow interval in which abrupt termination can leave the authoritative reward missing ... preserve the
initialized reward until atomic final replacement"). test.sh: publish_reward writes reward.txt.new and renames it onto
reward.txt (mv -f -T); _lock_reward_dir does the same with os.replace. reward.txt is never deleted or truncated once written
(only a planted directory is removed, before the first publish). Also, on 2026-11-10 (#404488): _run re-checks the elapsed
time when proc.wait returns and runs a final unthrottled limits check (watch-loop exit gate).
2026-11-11 (Pass@1 Reward Validation AR of #390027, Test Accuracy FAIL): the CPU rule of _Limits charged CPU time
against CPU_LIMIT x wall-clock + 0.5 s and stopped a compliant program on a host whose CPU accounting runs fast (2.097
CPUs charged to a load pinned to 2). Now exact: every live runner thread's Cpus_allowed_list must lie within
PINNED_CPUS (the set _sandbox pins); CPU time is only a backstop with CPU_ACCOUNTING_MARGIN = 1.25. Port into a task
with dev/shared/cpu_watchdog_fix.py (also adds the isolation paths cpu_pinned_long and cpu_thread_widen).

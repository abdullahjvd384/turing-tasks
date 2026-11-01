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

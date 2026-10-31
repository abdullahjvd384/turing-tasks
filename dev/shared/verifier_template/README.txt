Verifier template: copy these files into tasks/task-<id>/tests/ and adapt names, keys and the output contract only.

Copied on 2026-10-31 from tasks/task-393534/tests/ (vocal-response-cascades v1.1: passed every platform check, both
pass5 models failed). Kept here so the template survives when finished tasks are removed from the repo.
It carries every current verifier rule of CLAUDE.md: root-only reward directory, protected zero with an EXIT trap,
pytest under timeout, Popen/DEVNULL _run with process-group kill, seccomp network block, ALLOWLIST_GUARD, Decimal
output contract. When a rule changes, update this template too (python tools/make_upload.py --check all).

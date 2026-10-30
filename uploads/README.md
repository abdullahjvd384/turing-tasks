# Upload bundles

Zips that go to eval.turing.com. Always (re)build them with `python tools/make_upload.py <id>`.
The tool refuses packages with `authoring/`, caches, canary markers, personal info in
`task.toml`, an unprotected `tests/test.sh`, or a wrong closing line. Rebuild after every
change to `tasks/task-<id>/` of a task that is still in work. A zip is only as current as the date below.
The zips are local files only (ignored by git since 2026-10-30); rebuild one with `make_upload.py` when needed.

| Zip | Last committed | Status |
|---|---|---|
| `task-381730.zip` | 2026-10-10 | Completed and approved (both pass5 models failed), as stated by the author on 2026-10-13. Do not rebuild or replace. |
| `task-381774.zip` | 2026-10-08 | Completed and approved (both pass5 models failed), as stated by the author on 2026-10-13. Do not rebuild or replace. |
| `task-382876.zip` | 2026-10-12 | Completed and approved (both pass5 models failed), as stated by the author on 2026-10-13. Do not rebuild or replace. |

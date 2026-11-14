# Upload bundles

Zips that go to eval.turing.com. Always (re)build them with `python tools/make_upload.py <id>`.
The tool refuses packages with `authoring/`, caches, canary markers, personal info in
`task.toml`, an unprotected `tests/test.sh`, or a wrong closing line. Rebuild after every
change to `tasks/task-<id>/` of a task that is still in work. A zip is only as current as the date below.
The zips are local files only (ignored by git since 2026-10-30); rebuild one with `make_upload.py` when needed.

| Zip | Last committed | Status |
|---|---|---|
| `task-381730.zip` | 2026-11-14 | Platform slot **#380007**. Approved 2026-10-13, re-uploaded 2026-10-17; L2 review 2026-11-14 REJECTED it (Evaluation framing). v1.1.0 rework: rebuild with `make_upload.py 381730` (docs/task-381730/PROJECT_LOG.md 6.17). |

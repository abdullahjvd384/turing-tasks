# Upload bundles

Zips that go to eval.turing.com. Always (re)build them with `python tools/make_upload.py <id>`.
The tool refuses packages with `authoring/`, caches, canary markers, personal info in
`task.toml`, an unprotected `tests/test.sh`, or a wrong closing line. Rebuild after every
change to `tasks/task-<id>/`. A zip is only as current as the date below.

| Zip | Built | Status |
|---|---|---|
| `task-381730.zip` | 2026-10-08 08:19 | **Work in progress, do not upload.** v4 with the reviewer fixes (reward-path protection, no `authoring/`, no personal info), but the README Verification section still describes v3 and the controls/Harbor re-runs are pending. See `docs/task-381730/PROJECT_LOG.md` §7 and rebuild when done. |
| `task-381774.zip` | 2026-10-08 05:48 | Built by the task-381774 session; not checked here. Run `python tools/make_upload.py 381774` before uploading (on 2026-10-08 it still flagged `authoring/`). |

# Turing tasks — Terminal-Bench-Science (TB-Science)

> ⚠️ **Keep this repository PRIVATE.** It contains hidden grading data, ground truth and
> reference solutions. A public copy leaks the answers to the agents being evaluated (they have
> internet access) and puts benchmark data into training corpora.

Working repository for TB-Science tasks built on the Turing eval platform (eval.turing.com,
project "Terminal Bench Science", projectId 198).

| Task | Status | Folder |
|---|---|---|
| #381730 — `hawkes-branching-inference` (mathematical-sciences / statistics) | completed and approved (both pass5 models failed), see [docs/task-381730/PROJECT_LOG.md](docs/task-381730/PROJECT_LOG.md) | [tasks/task-381730/](tasks/task-381730/) |
| #381774 — `rough-volatility-inference` (mathematical-sciences / statistics) | completed and approved (both pass5 models failed), see [docs/task-381774/PROJECT_LOG.md](docs/task-381774/PROJECT_LOG.md) | [tasks/task-381774/](tasks/task-381774/) |
| #382876 — `incubation-period-truncated-linelist` (mathematical-sciences / statistics) | completed and approved (both pass5 models failed), see [docs/task-382876/PROJECT_LOG.md](docs/task-382876/PROJECT_LOG.md) | [tasks/task-382876/](tasks/task-382876/) |
| #381775 — `selective-publication-mean-effect` (mathematical-sciences / statistics) | in progress since 2026-10-13 (new task on a reused slot): built, reference calibrated (tolerance 0.040); blind trials, trap calibration, controls and Harbor runs unfinished, instruction not written; handover in §9 of [docs/task-381775/PROJECT_LOG.md](docs/task-381775/PROJECT_LOG.md) | [tasks/task-381775/](tasks/task-381775/) |

Status as stated by the author on 2026-10-13. The approved upload bundles are in
[uploads/](uploads/). Two further task slots were dropped on that date as too weak and removed
from the repository; a new idea is being researched for them.

## Repository layout

```
.
├── README.md                     this file
├── CLAUDE.md                     working rules for Claude Code on any machine
├── docs/
│   ├── REVIEW_CHECKS.md          every check the auto and human reviewers run
│   ├── IDEA_GENERATION.md        how to find and vet a TB-Science task idea
│   ├── HARDENING_PRINCIPLES.md   how to make a task break frontier models (author research)
│   ├── task-<id>/                per task: PROJECT_LOG.md (every step, feedback, fix),
│   │                             instruction-facts-checklist.md, design brief if any
│   └── resources/
│       ├── TB Science Trainer guidelines v2.docx
│       ├── [Terminal-Bench-Science] Data Quality.docx
│       └── tutorial_transcript.md   transcript + summary of tutorial_harbor.mp4 (video not in git)
├── tasks/task-<id>/              upload contents only: instruction.md task.toml README.md
│                                 environment/ solution/ tests/
└── dev/task-<id>/                never uploaded: provenance/ (generator) + evidence/
                                  (calibration, controls, blind trials, runs)
```

## Setting up a new machine (Windows)

1. **WSL2 + Ubuntu 24.04** (Harbor runs inside Linux):
   `wsl --install -d Ubuntu-24.04`, then create your Linux user.
2. **Docker Desktop** → Settings → Resources → WSL integration → enable **Ubuntu-24.04**.
   Check inside Ubuntu: `docker run --rm hello-world`.
3. **uv + Harbor** inside Ubuntu:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   source ~/.local/bin/env
   uv tool install harbor && harbor --version     # used: harbor 0.24.0
   ```
4. **Python for local analysis** (Windows or WSL): Python 3.11/3.12 with
   `numpy scipy pandas numba` (the task images pin numpy 1.26.4, scipy 1.13.1, pandas 2.2.2,
   numba 0.60.0).
5. Clone this repo (private) and open it in VS Code with Claude Code; `CLAUDE.md` loads
   automatically.

## Everyday commands (run inside Ubuntu)

```bash
T=/mnt/c/<path-to-repo>/tasks/task-381730
mkdir -p ~/hawkes-runs && cd ~/hawkes-runs          # keeps Harbor's jobs/ out of the task folder
docker info >/dev/null                              # wake Docker first (Harbor preflight has a 10 s timeout)

harbor run -p "$T" -a oracle -k 5 -n 2              # must be 5/5 reward 1
harbor run -p "$T" -a nop                           # must be reward 0
python3 /mnt/c/<path-to-repo>/dev/task-381730/evidence/run_controls.py "$T"   # all controls through the real verifier image
```

Regenerate data / recalibrate (Windows or WSL Python with numpy/scipy/pandas/numba):

```bash
PYTHONDONTWRITEBYTECODE=1 python dev/task-381730/provenance/generate_data.py          # deterministic, fixed seeds
PYTHONDONTWRITEBYTECODE=1 python dev/task-381730/evidence/calibrate.py tasks/task-381730 runs.jsonl 0 30 4   # resumable
python dev/task-381730/evidence/summarize_calibration.py runs.jsonl 0.10 0.07 0.10
```

## Uploading a task to eval.turing.com

Upload the **contents** of the task folder (not the folder itself) so the task root shows exactly:
`environment/  solution/  tests/  instruction.md  README.md  task.toml` — nothing
else (no `.gitignore`, no `jobs/`). Then *Save progress* → *Submit & continue*. Details and every
validator / auto-reviewer rule we hit are in [docs/task-381730/PROJECT_LOG.md](docs/task-381730/PROJECT_LOG.md).

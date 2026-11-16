# Turing tasks — Terminal-Bench-Science (TB-Science)

> ⚠️ **Keep this repository PRIVATE.** It contains hidden grading data, ground truth and
> reference solutions. A public copy leaks the answers to the agents being evaluated (they have
> internet access) and puts benchmark data into training corpora.

Working repository for TB-Science tasks built on the Turing eval platform (eval.turing.com,
project "Terminal Bench Science", projectId 198).

Each task lives in [tasks/](tasks/) as `tasks/task-<id>/`; its status, review history and fixes are in
`docs/task-<id>/PROJECT_LOG.md`. Upload bundles are built locally into [uploads/](uploads/) with
`python tools/make_upload.py <id>`.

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
T=/mnt/c/<path-to-repo>/tasks/task-<id>
mkdir -p ~/hawkes-runs && cd ~/hawkes-runs          # keeps Harbor's jobs/ out of the task folder
docker info >/dev/null                              # wake Docker first (Harbor preflight has a 10 s timeout)

harbor run -p "$T" -a oracle -k 5 -n 2              # must be 5/5 reward 1
harbor run -p "$T" -a nop                           # must be reward 0
python3 /mnt/c/<path-to-repo>/dev/task-<id>/evidence/run_controls.py "$T"   # all controls through the real verifier image
```

Regenerate data / recalibrate (Windows or WSL Python with numpy/scipy/pandas/numba):

```bash
PYTHONDONTWRITEBYTECODE=1 python dev/task-<id>/provenance/generate_data.py          # deterministic, fixed seeds
# calibration and controls: see the scripts and commands recorded in docs/task-<id>/PROJECT_LOG.md
```

## Uploading a task to eval.turing.com

Upload the **contents** of the task folder (not the folder itself) so the task root shows exactly:
`environment/  solution/  tests/  instruction.md  README.md  task.toml` — nothing
else (no `.gitignore`, no `jobs/`). Then *Save progress* → *Submit & continue*. Every
validator / auto-reviewer rule we hit is in [docs/REVIEW_CHECKS.md](docs/REVIEW_CHECKS.md) and
[docs/LESSONS_LEARNED.md](docs/LESSONS_LEARNED.md).

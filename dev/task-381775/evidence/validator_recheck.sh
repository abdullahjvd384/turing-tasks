#!/bin/bash
# Re-check after the script-validation fixes (2026-10-16): Dockerfiles without requirements files,
# literal reward paths in test.sh. Runs inside WSL Ubuntu-24.04.
REPO=$(cd "$(dirname "$(readlink -f "$0")")/../../.." && pwd)
EV="$REPO/dev/task-381775/evidence"
docker build -q -t selpub-verifier:local "$REPO/tasks/task-381775/tests" && docker run --rm selpub-verifier:local pip freeze | grep -i -E "numpy|scipy|pandas|numba|pytest" | tr '\n' ' '; echo
docker build -q -t selpub-agent:local "$REPO/tasks/task-381775/environment" && docker run --rm selpub-agent:local pip freeze | grep -i -E "numpy|scipy|pandas|numba|pytest" | tr '\n' ' '; echo
bash "$EV/controls.sh" write_reward reward_daemon nop
bash "$EV/harbor_short.sh"

#!/bin/bash
# Short re-verification after the exit-status / no-pipe verifier change (auto review 2026-10-15):
# the controls that touch the change, then Harbor oracle x1 + nop. Runs inside WSL Ubuntu-24.04.
REPO=$(cd "$(dirname "$(readlink -f "$0")")/../../.." && pwd)
EV="$REPO/dev/task-381775/evidence"
bash "$EV/controls.sh" oracle lingering_process 2>&1 | tee "$EV/logs/controls_short_recheck.log"
bash "$EV/harbor_short.sh" 2>&1 | tee "$EV/logs/harbor_short_recheck.log"

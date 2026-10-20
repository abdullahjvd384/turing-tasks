#!/bin/bash
# usage: bash lanes.sh   (inside WSL) waits for Docker, builds the verifier image, then runs both control lanes
D=$(cd "$(dirname "$0")" && pwd)
for i in $(seq 1 60); do
  if command -v docker > /dev/null && docker version --format '{{.Server.Version}}' > /dev/null 2>&1; then break; fi
  echo "waiting for docker ($i)"; sleep 10
done
docker version --format 'docker {{.Server.Version}}' || { echo "docker not available"; exit 2; }
rm -f "$D/control_results_A.json" "$D/control_results_B.json"
bash "$D/build.sh"
bash "$D/controls_v3.sh" control_results_A.json oracle independent no_inspection pooled_delay owner_one_pmf \
  start_min start_max v2like midday day_factors nop fixed_answer read_truth > "$D/logs/controls_A.log" 2>&1 &
bash "$D/controls_v3.sh" control_results_B.json write_reward reward_daemon symlink_truth extra_key string_numbers \
  duplicate_key lingering_process state_carry crash_after_output unlisted_package direct_dependency > "$D/logs/controls_B.log" 2>&1 &
wait
echo LANES_DONE
tail -n 3 "$D/logs/controls_A.log" "$D/logs/controls_B.log"

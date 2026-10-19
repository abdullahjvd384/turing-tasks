#!/bin/bash
# Wait for the orphaned control containers to finish, then collect their results (WSL).
cd /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-382838/evidence
declare -A L=([hist_density]=/tmp/spoilage_controls_98zzqht0/logs_hist_density [smooth_profile]=/tmp/spoilage_controls_bw_v7kq8/logs_smooth_profile [sieve_coarse]=/tmp/spoilage_controls_gpw021i2/logs_sieve_coarse)
left=3
while [ $left -gt 0 ]; do
  left=0
  for n in "${!L[@]}"; do
    d=${L[$n]}
    if [ -n "$d" ] && sudo -n true 2>/dev/null; then :; fi
    if [ -f "$d/ctrf.json" ] && [ -f "$d/reward.txt" -o -f "$d/reward.json" ]; then
      python3 harvest.py $n $d control_results_v4_H.json && L[$n]=""
    elif [ -n "$d" ]; then left=$((left+1)); fi
  done
  [ $left -gt 0 ] && { sleep 30; echo "tick $(date +%H:%M) waiting $left"; }
done
echo HARVEST_DONE

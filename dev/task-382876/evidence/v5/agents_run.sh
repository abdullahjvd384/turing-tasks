#!/bin/bash
E=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-382876/evidence
bash $E/v5/grade_agents.sh v4quick careful_v3 > $E/logs/agents_v110_a.log 2>&1 &
sleep 30
bash $E/v5/grade_agents.sh careful_v4 quick_v5 > $E/logs/agents_v110_b.log 2>&1 &
wait; echo AGENTS DONE

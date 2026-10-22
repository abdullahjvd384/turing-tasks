#!/bin/bash
# Constrained profile fits at the candidate tolerances, file group by file group as their free states appear.
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 NUMBA_NUM_THREADS=1 NUMBA_CACHE_DIR="$TEMP/nbc393545v4"
TM=${TM:-0.12}; TS=${TS:-0.30}
python profile_v4.py con profile_v4.jsonl 3 $TM $TS hidden_1 hidden_2 hidden_3 > logs/pv4_con_a.log 2>&1
for f in hidden_4 hidden_5 hidden_6; do
  until [ -f logs/pv4_state_$f.pkl ]; do sleep 30; done
done
python profile_v4.py con profile_v4.jsonl 3 $TM $TS hidden_4 hidden_5 hidden_6 > logs/pv4_con_b.log 2>&1
echo "profile con done"

PY=../../../.venv/Scripts/python.exe
run(){ $PY sem_s.py data/$1 $2 300 2>&1 | tail -1 >> res_q1.txt; }
( run p1 full; run p2 full; run p3 full ) &
( run p1 heur; run p2 heur; run p3 heur; run p1 plain; run p2 plain; run p3 plain ) &
wait

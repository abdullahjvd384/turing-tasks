#!/bin/bash
cd /c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-392739
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
python tests/generate_data.py . || exit 1
cd solution/evidence
rm -f fits_*.jsonl stress_check.jsonl stress_check_r6.jsonl answers.json fixed_answer.json control_results*.json
seq 0 9 | xargs -P 4 -I{} python stress_check.py {}
echo STRESS_DONE
python run_all.py 4 reference,comparator,cumulant4,cumulant34
echo MAIN_DONE
python run_all.py 4 chf_origin_90,chf_origin_75,single_stage,fixed_threshold
echo CHF_DONE

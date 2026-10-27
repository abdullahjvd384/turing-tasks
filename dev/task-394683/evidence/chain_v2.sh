#!/bin/bash
# Wait for the patched reference's hidden_3 record; if every quantile is within 0.02, launch the live oracle re-run
# in the verifier image (all six hidden datasets) right away.
cd "$(dirname "$0")"
until [ -s fits_v2.jsonl ]; do sleep 15; done
python - <<'PY'
import json, sys
truth = json.load(open("../../../tasks/task-394683/tests/data/ground_truth.json"))
r = json.loads(open("fits_v2.jsonl").readline())
errs = {k: r["answer"][k] / truth[r["dataset"]][k] - 1 for k in ("t10", "t50", "t90")}
print("V2", r["dataset"], {k: round(v, 4) for k, v in errs.items()}, r["seconds"], "s")
sys.exit(0 if max(abs(v) for v in errs.values()) <= 0.02 else 1)
PY
if [ $? -eq 0 ]; then
  rm -f ../../../tasks/task-394683/solution/evidence/control_results_a.json
  (MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-394683/evidence/oracle_stream.sh > logs/stream_a2.log 2>&1 &)
  echo ORACLE_LAUNCHED
else
  echo V2_FAILED
fi

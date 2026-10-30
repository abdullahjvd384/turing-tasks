#!/bin/bash
# Re-check after the last verifier edit (diagnostics helper without json.loads; 2026-10-30): rebuild the verifier
# image, one more verifier run on the oracle artifact (diagnostics.json must equal runs 1-5) and nop.
export PATH=$(echo "$PATH" | tr ':' '\n' | grep -v '^/mnt/c' | paste -sd:)
T=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393448
OUT=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393448/evidence/logs/v11
W=$HOME/bpalarm-final
docker build -q -t bpalarm-verifier:local "$T/tests" || exit 1
run() {
    L=$W/$1; rm -rf "$L"; mkdir -p "$L"; chmod 0777 "$L"
    t0=$(date +%s)
    docker run --rm --network none --cpus 2 --memory 4096m --memory-swap 4096m -v "$2:/root/estimator:ro" -v "$L:/logs/verifier" \
        bpalarm-verifier:local bash /tests/test.sh > "$L.stdout" 2>&1
    echo "$1: docker exit $?, $(( $(date +%s) - t0 )) s, reward $(cat "$L/reward.txt"), reward.json present: $([ -e "$L/reward.json" ] && echo yes || echo no), $(tail -1 "$L.stdout" | tr -s '=' ' ')"
}
mkdir -p $W/empty_est
run recheck_nop $W/empty_est &
run recheck_oracle $W/oracle_artifact
wait
mkdir -p "$OUT/recheck_oracle"; cp $W/recheck_oracle/diagnostics.json $W/recheck_oracle/ctrf.json $W/recheck_oracle/reward.txt "$OUT/recheck_oracle/"
cp $W/recheck_oracle.stdout "$OUT/recheck_oracle/pytest_stdout.txt"
sha256sum "$OUT/recheck_oracle/diagnostics.json" "$OUT/det_1/diagnostics.json" | sed "s#$OUT/##"
echo RECHECK DONE

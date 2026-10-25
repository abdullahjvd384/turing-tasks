#!/bin/bash
# Generate every dataset INSIDE the verifier image (Linux numerics), so the shipped files are exactly what the image
# regenerates. Writes environment/data/dataset_{1,2,3} and tests/data/hidden_{1..6} + ground_truth.json.
set -eu
T=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393490
D=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393490/evidence
for i in 1 2 3; do docker info >/dev/null 2>&1 && break; sleep 5; done
docker build -q -t mfpt-verifier:local "$T/tests" >/dev/null && echo BUILD_OK
docker run --rm -v /tmp:/host_tmp mfpt-verifier:local rm -rf /host_tmp/mfpt_gen
mkdir -p /tmp/mfpt_gen/env /tmp/mfpt_gen/tests
chmod 777 /tmp/mfpt_gen/env /tmp/mfpt_gen/tests
docker run --rm --network none -v /tmp/mfpt_gen:/out mfpt-verifier:local \
  python3 /tests/generate_data.py --env-out /out/env --tests-out /out/tests --facts /out/facts_gen.json
rm -rf "$T/environment/data"/dataset_* "$T/tests/data"/hidden_* "$T/tests/data/ground_truth.json"
cp -r /tmp/mfpt_gen/env/. "$T/environment/data/"
cp -r /tmp/mfpt_gen/tests/. "$T/tests/data/"
cp /tmp/mfpt_gen/facts_gen.json "$D/facts_gen.json"
echo GEN_DONE

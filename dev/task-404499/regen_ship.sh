#!/bin/bash
# Regenerate the shipped data inside the verifier image (Linux numerics), copy it into the task folder,
# rebuild both images, then check byte-for-byte regeneration. Run in WSL.
set -e
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-404499
DEV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-404499
OUTW=$HOME/regen404499; rm -rf "$OUTW"; mkdir -p "$OUTW"
docker run --rm --network none -v "$TASK/tests/generate_data.py:/g.py:ro" -v "$OUTW:/out" bars404499-verifier:local \
  bash -c 'python3 /g.py /out/r && chmod -R a+rwX /out'
echo "generated:"; find "$OUTW/r" -type f | sort
for k in 1 2 3 4 5 6; do cp "$OUTW/r/tests/data/hidden_$k/"* "$TASK/tests/data/hidden_$k/"; done
cp "$OUTW/r/tests/data/ground_truth.json" "$TASK/tests/data/ground_truth.json"
for d in 1 2 3; do cmp "$OUTW/r/environment/data/dataset_$d/bars.csv" "$TASK/environment/data/dataset_$d/bars.csv" && echo "dev dataset_$d unchanged"; done
cd "$DEV"; REPO=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks bash final_validation.sh build
bash regen_check.sh

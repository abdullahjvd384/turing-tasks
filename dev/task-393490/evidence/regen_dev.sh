#!/bin/bash
ENVDATA=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393490/environment/data
docker run --rm --network none -v "$ENVDATA":/envdata:ro force-verifier:local bash -c "mkdir -p /tmp/regen/environment/data && python3 -c \"import sys; sys.path.insert(0, '/tests'); import generate_data as G; [G.write(n, G.simulate(n, G.SPECS[n]['seed']), '/tmp/regen/environment/data/' + n) for n in G.DEV]\" && diff -r /tmp/regen/environment/data /envdata && echo REGEN_DEV_IDENTICAL"

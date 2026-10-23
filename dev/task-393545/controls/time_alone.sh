#!/bin/bash
# Wall time of the reference and of the aggregation control, ALONE, in the verifier image (1 CPU), per dataset.
for name in oracle agg_kcycle; do
  d=$HOME/amrc-runs/solver_$name
  for ds in 1 2 3 4; do
    s=$(date +%s.%N)
    docker run --rm --cpus=1 --memory=4096m --network=none -v $d:/root/solver:ro amrc-verifier:local \
      bash -c "mkdir -p /root/problem && cp /tests/problem_geom3d.py /root/problem/geom3d.py && cp /tests/problem_field3d.py /root/problem/field3d.py && timeout 600 python3 /root/solver/amr_poisson3d.py --fields /tests/data/hidden_fields_$ds.json --output /tmp/o.json" >/dev/null 2>&1
    echo "$name dataset $ds wall $(echo "$(date +%s.%N) - $s" | bc) s (includes container start)"
  done
done

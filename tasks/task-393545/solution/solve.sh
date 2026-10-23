#!/bin/bash
set -euo pipefail
cd /root

# Install the reference solver and its two helper modules as the deliverable
mkdir -p /root/solver
cp /solution/amr_poisson3d.py /solution/geom3d.py /solution/field3d.py /root/solver/

# Exercise it on the development fields file
python3 /root/solver/amr_poisson3d.py --fields /root/data/fields_dev.json --output /tmp/k_eff_dev.json
cat /tmp/k_eff_dev.json

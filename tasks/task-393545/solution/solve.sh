#!/bin/bash
set -euo pipefail
cd /root

# Install the reference solver as the deliverable (it imports the helper modules from /root/problem)
mkdir -p /root/solver
cp /solution/amr_poisson3d.py /root/solver/amr_poisson3d.py

# Exercise it on the development fields file
python3 /root/solver/amr_poisson3d.py --fields /root/data/fields_dev.json --output /tmp/k_eff_dev.json
cat /tmp/k_eff_dev.json

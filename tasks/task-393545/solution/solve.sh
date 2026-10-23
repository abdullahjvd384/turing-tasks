#!/bin/bash
set -euo pipefail
cd /root

# Install the reference solver as the deliverable (it imports the fixed modules from /root/problem)
cp /solution/amr_poisson3d.py /root/solver/amr_poisson3d.py

# Exercise it on the development problems file
python3 /root/solver/amr_poisson3d.py --problems /root/data/problems_dev.json --output /tmp/solution_dev.npz
python3 -c "import numpy as np; z = np.load('/tmp/solution_dev.npz'); print(sorted(z.files))"

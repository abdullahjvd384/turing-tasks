"""Generate the problems files (seeded; reproduces the shipped files byte for byte).

python3 generate_data.py <tests/data dir> [<environment/data dir>]

Every file is a JSON list of three sources {"xc", "yc", "zc", "width", "Q"} from the family stated in the
instruction: xc in [0.08, 0.92], yc and zc in [0.04, 0.96], width in [1/64, 1/32], |Q| in [0.25, 2] with
either sign. Each additional dataset holds one source centered within 3 fine cells of a coarse-fine plane,
one within 0.08 of a zero-flux face, and one anywhere in the family; none of this is a solver input.
"""
import json
import sys
from pathlib import Path

import numpy as np

H_FINE = 1.0 / 128.0
PLANES = (("x", 8), ("x", 120), ("y", 8), ("y", 120), ("z", 24), ("z", 104))   # fine-lattice indices
AXES = {"x": 0, "y": 1, "z": 2}
LO = np.array([0.08, 0.04, 0.04])
HI = np.array([0.92, 0.96, 0.96])


def _src(c, rng):
    q = float(rng.uniform(0.25, 2.0)) * float(rng.choice([-1.0, 1.0]))
    return {"xc": round(float(c[0]), 6), "yc": round(float(c[1]), 6), "zc": round(float(c[2]), 6),
            "width": round(float(rng.uniform(1 / 64, 1 / 32)), 6), "Q": round(q, 6)}


def _patch_point(rng):
    """A point strictly inside the patch's transverse extent, on any of the six coarse-fine planes."""
    return np.array([rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9), rng.uniform(0.22, 0.78)])


def problems(seed):
    rng = np.random.default_rng(seed)
    out = []
    ax_name, plane = PLANES[int(rng.integers(len(PLANES)))]
    c = _patch_point(rng)
    c[AXES[ax_name]] = (plane + rng.uniform(-3.0, 3.0)) * H_FINE
    out.append(_src(np.clip(c, LO, HI), rng))
    c = rng.uniform(LO, HI)
    a = int(rng.integers(1, 3))                                 # y or z: the zero-flux faces
    c[a] = rng.uniform(0.04, 0.08) if rng.random() < 0.5 else rng.uniform(0.92, 0.96)
    out.append(_src(c, rng))
    out.append(_src(rng.uniform(LO, HI), rng))
    order = rng.permutation(3)
    return [out[i] for i in order]


def write(path, srcs):
    path.write_text(json.dumps(srcs, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    tests = Path(sys.argv[1])
    tests.mkdir(parents=True, exist_ok=True)
    for k in range(1, 5):
        write(tests / f"hidden_problems_{k}.json", problems(20261023 + 1000 * k))
    if len(sys.argv) > 2:
        env = Path(sys.argv[2])
        env.mkdir(parents=True, exist_ok=True)
        dev = [{"xc": 0.5, "yc": 0.5, "zc": 0.78125, "width": round(1 / 48, 6), "Q": 1.0}] + problems(7)[:2]
        write(env / "problems_dev.json", dev)

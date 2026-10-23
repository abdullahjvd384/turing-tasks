"""Generate the fields files (seeded; reproduces the shipped files byte for byte).

python3 generate_data.py <tests/data dir> [<environment/data dir>]

Each fields file is a JSON array of FIELDS_PER_FILE fields; each field is {"boxes": [[x0, x1, y0, y1, z0, z1, beta],
...]} on the 128 fine lattice (even bounds, pairwise disjoint boxes, background beta = 1), as stated in the
instruction. A field is a random layout of connected inclusion components: chains of boxes joined by necks of
2 x 2 fine cells (one coarse cell) and 6 or 8 cells long (box sides 10-22 fine cells), and isolated boxes; some chains and boxes cross the
coarse-fine planes of the patch (8, 120, 8, 120, 24, 104). Every component has one conductivity, conducting
(10^U(2, 5)) with probability 0.65, else insulating (10^U(-4, -2)), rounded to 4 significant digits. Components
are at least 6 fine cells apart and at least 2 fine cells from every domain face.
"""
import json
import sys
from pathlib import Path

import numpy as np

FIELDS_PER_FILE = 8

_WALL_LO, _WALL_HI = 2, 126   # every bound in [2, 126]: >= 2 fine cells from every face
_CLEAR = 6                    # minimum gap between components (fine cells, along some axis)

_R_FINE = (12, 116, 12, 116, 28, 100)       # >= 4 cells inside every patch face
_R_SLAB_LO = (2, 126, 2, 126, 2, 20)        # coarse slab below the patch
_R_SLAB_HI = (2, 126, 2, 126, 108, 126)     # coarse slab above the patch


def _even(rng, lo, hi):
    """Random even integer in [lo, hi] (lo, hi even)."""
    return 2 * int(rng.integers(lo // 2, hi // 2 + 1))


def _bbox_union(rows):
    r = np.array([rw[:6] for rw in rows])
    return (r[:, 0].min(), r[:, 1].max(), r[:, 2].min(), r[:, 3].max(), r[:, 4].min(), r[:, 5].max())


def _bbox_clear(b1, b2, gap):
    """True if some axis separates the boxes b1 and b2 by at least `gap` cells."""
    for a in range(3):
        if b1[2 * a] - b2[2 * a + 1] >= gap or b2[2 * a] - b1[2 * a + 1] >= gap:
            return True
    return False


def _transverse(rng, region, axis, sizes, prev=None):
    """Even transverse bounds {axis: (lo, hi)} of one box; with `prev`, at least 4 cells of overlap
    with prev's bounds on each transverse axis."""
    out = {}
    for a in range(3):
        if a == axis:
            continue
        rlo, rhi = region[2 * a], region[2 * a + 1]
        L = sizes[a]
        if prev is None:
            lo_min, lo_max = rlo, rhi - L
        else:
            plo, phi = prev[a]
            lo_min, lo_max = max(rlo, plo - (L - 4)), min(rhi - L, phi - 4)
        if lo_min > lo_max:
            return None
        lo = _even(rng, lo_min, lo_max)
        out[a] = (lo, lo + L)
    return out


def _make_cluster(rng, n_boxes, side_rng, axis, region, cross):
    """One cluster of n_boxes boxes along `axis` joined by necks of length 6 or 8.

    cross: None; ("neck", plane, k): neck k crosses the plane normal to `axis` and starts 4 cells
    below it; or ("box", plane, k): box k straddles that plane with >= 4 cells on each side.
    Returns rows (x0, x1, y0, y1, z0, z1, kind) or None."""
    Ls = [_even(rng, side_rng[0], side_rng[1]) for _ in range(n_boxes)]
    gaps = [_even(rng, 6, 8) for _ in range(n_boxes - 1)]
    span = sum(Ls) + sum(gaps)
    rlo, rhi = region[2 * axis], region[2 * axis + 1]
    if cross is None:
        if rhi - span < rlo:
            return None
        s0 = _even(rng, rlo, rhi - span)
    elif cross[0] == "neck":
        plane, k = cross[1], cross[2]
        s0 = plane - 4 - sum(Ls[:k + 1]) - sum(gaps[:k])
    else:
        plane, k = cross[1], cross[2]
        below = _even(rng, 4, min(Ls[k] - 4, 10))
        s0 = plane - below - sum(Ls[:k]) - sum(gaps[:k])
    if s0 < rlo or s0 + span > rhi or s0 % 2:
        return None
    tlist, prev = [], None
    for _ in range(n_boxes):
        sz = {a: _even(rng, side_rng[0], side_rng[1]) for a in range(3)}
        tr = _transverse(rng, region, axis, sz, prev=prev)
        if tr is None:
            return None
        tlist.append(tr)
        prev = tr
    rows, s = [], s0
    for i in range(n_boxes):
        b = [0] * 6
        b[2 * axis], b[2 * axis + 1] = s, s + Ls[i]
        for a, (lo, hi) in tlist[i].items():
            b[2 * a], b[2 * a + 1] = lo, hi
        rows.append((*b, "box"))
        if i < n_boxes - 1:
            nb = [0] * 6
            nb[2 * axis], nb[2 * axis + 1] = s + Ls[i], s + Ls[i] + gaps[i]
            for a in range(3):
                if a == axis:
                    continue
                ov_lo = max(tlist[i][a][0], tlist[i + 1][a][0])
                ov_hi = min(tlist[i][a][1], tlist[i + 1][a][1])
                nlo = _even(rng, ov_lo, ov_hi - 2)
                nb[2 * a], nb[2 * a + 1] = nlo, nlo + 2
            rows.append((*nb, "neck"))
            s += Ls[i] + gaps[i]
    return rows


def _make_isolated(rng, side_rng, region, cross):
    """One isolated box; cross = None or (axis, plane): straddles the plane with >= 4 cells on each side."""
    b = [0] * 6
    for a in range(3):
        L = _even(rng, side_rng[0], side_rng[1])
        rlo, rhi = region[2 * a], region[2 * a + 1]
        if cross is not None and cross[0] == a:
            plane = cross[1]
            below = _even(rng, 4, L - 4)
            lo = plane - below
        else:
            if rhi - L < rlo:
                return None
            lo = _even(rng, rlo, rhi - L)
        if lo < rlo or lo + L > rhi:
            return None
        b[2 * a], b[2 * a + 1] = lo, lo + L
    return [(*b, "iso")]


def _plan(rng):
    """Random component plan of one field: (kind, args) entries, most constrained first."""
    crossings = [("neck", 2, 24, (12, 116, 12, 116, 2, 100)), ("box", 2, 104, (12, 116, 12, 116, 28, 126)),
                 ("box", 1, 120, (12, 116, 12, 126, 28, 100)), ("box", 0, 8, (2, 116, 12, 116, 28, 100)),
                 ("neck", 2, 104, (12, 116, 12, 116, 28, 126)), ("box", 2, 24, (12, 116, 12, 116, 2, 100))]
    out = []
    for i in rng.permutation(len(crossings))[:int(rng.integers(2, 5))]:
        kind, axis, plane, region = crossings[i]
        nb = int(rng.integers(2, 4))
        k = int(rng.integers(0, nb - 1)) if kind == "neck" else int(rng.integers(0, nb))
        out.append(("cluster", (nb, (10, 20), axis, region, (kind, plane, k))))
    for _ in range(int(rng.integers(1, 3))):
        out.append(("cluster", (int(rng.integers(2, 4)), (10, 18), int(rng.integers(0, 2)),
                                _R_SLAB_LO if rng.random() < 0.5 else _R_SLAB_HI, None)))
    for _ in range(int(rng.integers(3, 6))):
        out.append(("cluster", (int(rng.integers(2, 5)), (10, 20), int(rng.integers(0, 3)), _R_FINE, None)))
    for _ in range(int(rng.integers(1, 4))):
        axis, plane = [(0, 8), (0, 120), (1, 8), (1, 120), (2, 24), (2, 104)][int(rng.integers(6))]
        region = [2, 126, 2, 126, 2, 126]
        out.append(("iso", ((10, 16), tuple(region), (axis, plane))))
    for _ in range(int(rng.integers(8, 15))):
        out.append(("iso", ((10, 22), _R_FINE, None)))
    for _ in range(int(rng.integers(4, 9))):
        out.append(("iso", ((10, 18), _R_SLAB_LO if rng.random() < 0.5 else _R_SLAB_HI, None)))
    return out


def make_field(seed):
    """One field: list of boxes [x0, x1, y0, y1, z0, z1, beta]."""
    rng = np.random.default_rng(seed)
    comps, bboxes = [], []
    for kind, args in _plan(rng):
        for _ in range(3000):
            rows = _make_cluster(rng, *args) if kind == "cluster" else _make_isolated(rng, *args)
            if rows is None:
                continue
            bb = _bbox_union(rows)
            if min(bb) < _WALL_LO or max(bb) > _WALL_HI:
                continue
            if all(_bbox_clear(bb, ob, _CLEAR) for ob in bboxes):
                bboxes.append(bb)
                comps.append(rows)
                break
    boxes = []
    for rows in comps:
        if rng.random() < 0.65:
            beta = 10.0 ** rng.uniform(2.0, 5.0)
        else:
            beta = 10.0 ** rng.uniform(-4.0, -2.0)
        beta = float(f"{beta:.4g}")
        boxes.extend([int(v) for v in r[:6]] + [beta] for r in rows)
    return boxes


def write(path, fields):
    path.write_text(json.dumps([{"boxes": f} for f in fields], separators=(",", ":")) + "\n",
                    encoding="utf-8", newline="\n")


if __name__ == "__main__":
    tests = Path(sys.argv[1])
    tests.mkdir(parents=True, exist_ok=True)
    for k in range(1, 5):
        write(tests / f"hidden_fields_{k}.json", [make_field(20261023 + 1000 * k + j) for j in range(FIELDS_PER_FILE)])
    if len(sys.argv) > 2:
        env = Path(sys.argv[2])
        env.mkdir(parents=True, exist_ok=True)
        write(env / "fields_dev.json", [make_field(77 + j) for j in range(FIELDS_PER_FILE)])

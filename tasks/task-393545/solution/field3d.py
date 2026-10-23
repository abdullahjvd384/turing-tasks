"""Reading and painting of conductivity fields files (helper module of the reference solver).

A fields file is a JSON array of fields. Each field is an object with exactly one key, "boxes": an array
of boxes [x0, x1, y0, y1, z0, z1, beta], where the six bounds are EVEN integers with
0 <= x0 < x1 <= 128 (likewise y, z) on the fine lattice of 128 cells per axis, and beta > 0 is the
conductivity inside the box. The box covers the fine cells with global indices x0 <= i < x1,
y0 <= j < y1, z0 <= k < z1 and the coarse cells x0/2 <= I < x1/2 (likewise J, K). Boxes are pairwise
disjoint; outside every box beta = 1. Because every bound is even, beta is constant on each coarse cell.
"""
import json

import numpy as np

FIELD_N = 128


def _check_box(b):
    if not isinstance(b, list) or len(b) != 7:
        raise ValueError(f"a box must be a list of 7 numbers: {b!r}")
    bounds = b[:6]
    if not all(isinstance(v, int) and not isinstance(v, bool) for v in bounds):
        raise ValueError(f"box bounds must be integers: {b!r}")
    for a in range(3):
        lo, hi = bounds[2 * a], bounds[2 * a + 1]
        if lo % 2 or hi % 2 or not 0 <= lo < hi <= FIELD_N:
            raise ValueError(f"box bounds must be even with 0 <= lo < hi <= {FIELD_N}: {b!r}")
    beta = float(b[6])
    if not beta > 0.0 or not np.isfinite(beta):
        raise ValueError(f"box conductivity must be positive: {b!r}")
    return tuple(bounds) + (beta,)


def read_fields(path):
    """List of fields, each a list of boxes (x0, x1, y0, y1, z0, z1, beta)."""
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, list) or not data:
        raise ValueError("a fields file holds a non-empty JSON array")
    fields = []
    for f in data:
        if not isinstance(f, dict) or set(f) != {"boxes"}:
            raise ValueError("each field is an object with exactly the key 'boxes'")
        fields.append([_check_box(b) for b in f["boxes"]])
    return fields


def beta_grid(boxes, n):
    """float64 (n, n, n) cell values of beta on an n^3 grid of [0,1]^3, n = 64 or 128."""
    assert FIELD_N % n == 0
    s = FIELD_N // n
    out = np.ones((n, n, n))
    for (x0, x1, y0, y1, z0, z1, beta) in boxes:
        out[x0 // s:x1 // s, y0 // s:y1 // s, z0 // s:z1 // s] = beta
    return out


def beta_composite(boxes, cfg):
    """(beta on the full coarse grid, beta on the fine patch) for a geom3d.AMRConfig."""
    bc = beta_grid(boxes, cfg.base_n)
    bfull = beta_grid(boxes, cfg.fine_n)
    x0, x1, y0, y1, z0, z1 = cfg.patch_box
    return bc, np.ascontiguousarray(bfull[x0:x1, y0:y1, z0:z1])

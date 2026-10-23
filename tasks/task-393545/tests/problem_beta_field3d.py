"""Conductivity field, boundary conditions and sources of the composite problem (fixed; do not modify).

Field family "chain22", SEED = 20261023, contrast K = 1e4. beta is a pure deterministic function of
position: beta = 1 in the background and beta = K inside a fixed set of axis-aligned inclusion boxes
with INTEGER bounds on the fine lattice (128 cells per axis), all bounds EVEN, so beta is constant on
every coarse cell and center sampling is exact on both levels.

  * 8 chained clusters: 21 member boxes joined by 13 necks (2 x 2 fine cells in cross-section, i.e.
    one coarse cell, 6 or 8 fine cells long, beta = K, exact face abutment):
      - 3 clusters inside the patch, 2 clusters in the coarse slabs below and above the patch,
      - 3 clusters crossing a coarse-fine plane (a neck through z = 24, boxes straddling z = 104
        and y = 120);
  * 14 isolated boxes (3 of them crossing the coarse-fine planes x = 8, z = 24 and z = 104).

That is 22 connected components on the 128^3 mask, pairwise at least 6 fine cells apart (6-connected
distance), none within 2 fine cells of any domain face, at least 6 of them crossing a coarse-fine plane.
All of this is re-verified at import (pure numpy, well under a second).

Boundary conditions: u = 0 on x = 0 and x = 1 (DIRICHLET_AXES = (0,)); zero normal flux on the four
faces y = 0, y = 1, z = 0, z = 1.

Sources: fixed-integral Gaussians f(x) = c * exp(-|x - x_c|^2 / (2 width^2)), with c chosen so that
the DISCRETE integral over the active composite cells, sum_i V_i f_i, equals Q exactly.
"""
import numpy as np

import geom3d

FIELD_FAMILY = "chain22"
SEED = 20261023
K_CONTRAST = 1.0e4
FIELD_N = 128                 # field-definition lattice (the fine lattice of geom3d)
DIRICHLET_AXES = (0,)         # u = 0 on the two faces normal to x; zero flux on the other four

_PATCH = geom3d.PATCH_BOX     # (8, 120, 8, 120, 24, 104)

# ------------------------------------------------------------------------------------------
# deterministic generator
# ------------------------------------------------------------------------------------------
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


# (name, boxes, side range, chain axis, region, crossing)
_CLUSTER_PLAN = [
    ("cross_neck_z24", 3, (8, 14), 2, (12, 116, 12, 116, 2, 100), ("neck", 24, 0)),
    ("cross_box_z104", 3, (8, 14), 2, (12, 116, 12, 116, 28, 126), ("box", 104, 1)),
    ("cross_box_y120", 2, (8, 14), 1, (12, 116, 12, 126, 28, 100), ("box", 120, 1)),
    ("slab_lo", 3, (8, 16), 0, _R_SLAB_LO, None),
    ("slab_hi", 2, (8, 16), 1, _R_SLAB_HI, None),
    ("fine_a", 3, (8, 14), 0, _R_FINE, None),
    ("fine_b", 3, (8, 14), 1, _R_FINE, None),
    ("fine_c", 2, (8, 14), 2, _R_FINE, None),
]

_ISO_PLAN = (
    [("iso_x8", (8, 12), (2, 116, 12, 116, 28, 100), (0, 8)),
     ("iso_z24", (8, 12), (12, 116, 12, 116, 2, 100), (2, 24)),
     ("iso_z104", (8, 12), (12, 116, 12, 116, 28, 126), (2, 104))]
    + [(f"iso_fine{i}", (8, 14), _R_FINE, None) for i in range(6)]
    + [(f"iso_slo{i}", (8, 16), _R_SLAB_LO, None) for i in range(3)]
    + [(f"iso_shi{i}", (8, 16), _R_SLAB_HI, None) for i in range(2)]
)

N_BOXES, N_NECKS, N_ISOLATED = 21, 13, 14
N_COMPONENTS_EXPECTED = 22


def _generate():
    """Seeded rejection sampling; returns rows (x0, x1, y0, y1, z0, z1, kind, component id)."""
    rng = np.random.default_rng(SEED)
    rows_all, boxes = [], []

    def place(gen, name, tries=5000):
        for _ in range(tries):
            rows = gen(rng)
            if rows is None:
                continue
            bb = _bbox_union(rows)
            if min(bb) < _WALL_LO or max(bb) > _WALL_HI:
                continue
            if all(_bbox_clear(bb, ob, _CLEAR) for ob in boxes):
                cid = len(boxes)
                boxes.append(bb)
                rows_all.extend((*r, cid) for r in rows)
                return
        raise RuntimeError(f"could not place component {name}")

    for (name, nb, srng, axis, region, cross) in _CLUSTER_PLAN:
        place(lambda g, nb=nb, srng=srng, axis=axis, region=region, cross=cross:
              _make_cluster(g, nb, srng, axis, region, cross), name)
    for (name, srng, region, cross) in _ISO_PLAN:
        place(lambda g, srng=srng, region=region, cross=cross: _make_isolated(g, srng, region, cross), name)
    return rows_all


ROWS = _generate()


def rows_array():
    """(48, 7) int array: x0, x1, y0, y1, z0, z1, component id (bounds on the 128 lattice)."""
    return np.array([[*r[:6], r[7]] for r in ROWS], dtype=np.int64)


# ------------------------------------------------------------------------------------------
# painting (cell-center sampling)
# ------------------------------------------------------------------------------------------
def _index_range(lo, hi, n):
    """Cells of an n-grid whose CENTERS lie in [lo / FIELD_N, hi / FIELD_N)."""
    i0 = int(np.ceil(lo * n / FIELD_N - 0.5))
    i1 = int(np.ceil(hi * n / FIELD_N - 0.5))
    return max(i0, 0), min(i1, n)


def paint_mask(n):
    """bool (n, n, n): inclusion mask on an n^3 grid of [0,1]^3 (exact for n = 64 and 128)."""
    m = np.zeros((n, n, n), dtype=bool)
    for (x0, x1, y0, y1, z0, z1, _k, _c) in ROWS:
        i0, i1 = _index_range(x0, x1, n)
        j0, j1 = _index_range(y0, y1, n)
        k0, k1 = _index_range(z0, z1, n)
        m[i0:i1, j0:j1, k0:k1] = True
    return m


def paint_comp_ids(n):
    """int16 (n, n, n): component id + 1 inside an inclusion, else 0."""
    m = np.zeros((n, n, n), dtype=np.int16)
    for (x0, x1, y0, y1, z0, z1, _k, c) in ROWS:
        i0, i1 = _index_range(x0, x1, n)
        j0, j1 = _index_range(y0, y1, n)
        k0, k1 = _index_range(z0, z1, n)
        sub = m[i0:i1, j0:j1, k0:k1]
        assert ((sub == 0) | (sub == c + 1)).all(), "boxes of different components overlap"
        sub[:] = c + 1
    return m


def beta_grid(n):
    """float64 (n, n, n) cell-centered beta on an n^3 grid of [0,1]^3."""
    return np.where(paint_mask(n), K_CONTRAST, 1.0)


def beta_composite(cfg):
    """(beta on the full coarse grid (base^3, covered cells included), beta on the fine patch)."""
    bc = beta_grid(cfg.base_n)
    bfull = beta_grid(cfg.fine_n)
    x0, x1, y0, y1, z0, z1 = cfg.patch_box
    return bc, np.ascontiguousarray(bfull[x0:x1, y0:y1, z0:z1])


# ------------------------------------------------------------------------------------------
# import-time self-verification
# ------------------------------------------------------------------------------------------
def _shift_pairs(shape):
    prs = []
    for a in range(3):
        lo, hi = [slice(None)] * 3, [slice(None)] * 3
        lo[a], hi[a] = slice(None, -1), slice(1, None)
        prs.append((tuple(lo), tuple(hi)))
    return prs


def _label_count(mask, cap=1000):
    """Independent 6-connected component count by max-label diffusion."""
    lab = np.where(mask, np.arange(1, mask.size + 1, dtype=np.int32).reshape(mask.shape), 0)
    prs = _shift_pairs(mask.shape)
    for _ in range(cap):
        new = lab.copy()
        for (lo, hi) in prs:
            np.maximum(new[hi], np.where(mask[hi] & mask[lo], lab[lo], 0), out=new[hi])
            np.maximum(new[lo], np.where(mask[lo] & mask[hi], lab[hi], 0), out=new[lo])
        if np.array_equal(new, lab):
            return int(np.unique(lab[mask]).size)
        lab = new
    raise RuntimeError("label diffusion did not converge")


def _no_cross_adjacency(ids):
    for (lo, hi) in _shift_pairs(ids.shape):
        a, b = ids[lo], ids[hi]
        if ((a > 0) & (b > 0) & (a != b)).any():
            return False
    return True


def _dilate_max(ids, rounds):
    out = ids.copy()
    prs = _shift_pairs(ids.shape)
    for _ in range(rounds):
        cur = out.copy()
        for (lo, hi) in prs:
            np.maximum(out[hi], cur[lo], out=out[hi])
            np.maximum(out[lo], cur[hi], out=out[lo])
    return out


_SUMMARY = None


def verify_field():
    """Re-check the layout described in the module docstring; returns a summary (cached)."""
    global _SUMMARY
    if _SUMMARY is not None:
        return _SUMMARY
    kinds = [r[6] for r in ROWS]
    counts = (kinds.count("box"), kinds.count("neck"), kinds.count("iso"))
    assert counts == (N_BOXES, N_NECKS, N_ISOLATED), counts
    assert len({r[7] for r in ROWS}) == N_COMPONENTS_EXPECTED
    for r in ROWS:
        assert all(b % 2 == 0 and _WALL_LO <= b <= _WALL_HI for b in r[:6]), r
    by_comp = {}
    for r in ROWS:
        by_comp.setdefault(r[7], []).append(r)
    for rs in by_comp.values():
        boxes = [r for r in rs if r[6] in ("box", "iso")]
        for nk in (r for r in rs if r[6] == "neck"):
            ext = [nk[2 * a + 1] - nk[2 * a] for a in range(3)]
            ax = int(np.argmax(ext))
            assert sorted(ext[a] for a in range(3) if a != ax) == [2, 2] and ext[ax] in (6, 8), nk
            inside = [bx for bx in boxes if all(bx[2 * a] <= nk[2 * a] and nk[2 * a + 1] <= bx[2 * a + 1]
                                                for a in range(3) if a != ax)]
            assert any(bx[2 * ax + 1] == nk[2 * ax] for bx in inside), ("neck not abutting", nk)
            assert any(bx[2 * ax] == nk[2 * ax + 1] for bx in inside), ("neck not abutting", nk)
    m64, m128 = paint_mask(64), paint_mask(128)
    assert np.array_equal(m128, m64.repeat(2, 0).repeat(2, 1).repeat(2, 2)), "128 mask != upsampled 64 mask"
    n_labels = _label_count(m64)
    assert n_labels == N_COMPONENTS_EXPECTED, n_labels
    ids = paint_comp_ids(128)
    assert _no_cross_adjacency(ids) and _no_cross_adjacency(_dilate_max(ids, 2)), "clearance < 5 cells"
    x0, x1, y0, y1, z0, z1 = _PATCH
    inpatch = np.zeros((128,) * 3, dtype=bool)
    inpatch[x0:x1, y0:y1, z0:z1] = True
    crossers = sorted(set(np.unique(ids[inpatch])) & set(np.unique(ids[~inpatch])) - {0})
    assert len(crossers) >= 6, crossers
    for sl in (ids[:2], ids[-2:], ids[:, :2], ids[:, -2:], ids[..., :2], ids[..., -2:]):
        assert not (sl > 0).any(), "an inclusion lies within 2 fine cells of a domain face"
    _SUMMARY = {"family": FIELD_FAMILY, "seed": SEED, "K": K_CONTRAST, "rows": len(ROWS),
                "boxes": counts[0], "necks": counts[1], "isolated": counts[2], "components": n_labels,
                "crossing_components": len(crossers), "inclusion_volume_fraction": float(m128.mean())}
    return _SUMMARY


verify_field()


# ------------------------------------------------------------------------------------------
# sources
# ------------------------------------------------------------------------------------------
SOURCE_KEYS = ("xc", "yc", "zc", "width", "Q")


def canonical_source(cfg=None):
    """Canonical source: 4 fine cells inside the z = 104 coarse-fine plane, at the patch's (x, y)
    center, width (standard deviation) 1/48, Q = 1."""
    cfg = cfg or geom3d.BASE64
    x0, x1, y0, y1, z0, z1 = cfg.patch_box
    h = cfg.h
    return {"xc": 0.5 * (x0 + x1) * h, "yc": 0.5 * (y0 + y1) * h, "zc": (z1 - 4) * h,
            "width": 1.0 / 48.0, "Q": 1.0}


def rhs_arrays(cfg, source):
    """(fc, ff): source DENSITY on the full coarse grid (covered cells zero) and on the fine patch,
    scaled so that H^3 * sum(fc) + h^3 * sum(ff) == Q."""
    sig2 = 2.0 * float(source["width"]) ** 2
    cx, cy, cz = float(source["xc"]), float(source["yc"]), float(source["zc"])

    def g(c1d, c):
        return np.exp(-((c1d - c) ** 2) / sig2)

    xc1 = cfg.coarse_centers_1d()
    fc = g(xc1, cx)[:, None, None] * g(xc1, cy)[None, :, None] * g(xc1, cz)[None, None, :]
    fc = fc * cfg.active_coarse()
    ff = (g(cfg.fine_centers_1d(0), cx)[:, None, None] * g(cfg.fine_centers_1d(1), cy)[None, :, None]
          * g(cfg.fine_centers_1d(2), cz)[None, None, :])
    total = cfg.H ** 3 * float(fc.sum()) + cfg.h ** 3 * float(ff.sum())
    scale = float(source["Q"]) / total
    return np.ascontiguousarray(fc * scale), np.ascontiguousarray(ff * scale)


if __name__ == "__main__":
    import json
    print(json.dumps(verify_field(), indent=2))

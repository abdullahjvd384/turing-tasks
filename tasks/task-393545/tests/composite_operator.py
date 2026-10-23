"""Independent assembly of the composite operator A (offline ground truth: tests/compute_truth.py).

Written directly from the specification in instruction.md, as an explicit list of directed matrix entries
(COO) in the A-form (A u approximates -div(beta grad u)). It shares no code with the reference solver,
which works with structured face-conductance arrays in the volume-weighted form B = D A.

Unknowns: the active coarse cells (coarse cells not covered by the patch), in C order of their
(i, j, k) index, followed by every fine patch cell in C order. With V_i = H^3 for coarse and h^3 for
fine cells:
  * same-level face between cells P and Q of a level with spacing d (both unknowns):
        T = harm(beta_P, beta_Q) / d^2,  A[P,P] += T,  A[P,Q] -= T  (and symmetrically);
  * a face of a coarse cell on x = 0 or x = 1 (Dirichlet, u = g):  A[P,P] += 2 beta_P / H^2 and the
    right-hand side gets 2 beta_P g / H^2 (g = 1 on x = 0, g = 0 on x = 1);
  * a face on y = 0, y = 1, z = 0 or z = 1 (zero flux): nothing;
  * each 2 x 2 fine subface between a fine cell F on the patch boundary and the active coarse cell C
    across it: T_cf = harm(beta_F, beta_C) / (1.5 h),
        A[F,C] = -T_cf / h,  A[F,F] += T_cf / h,
        A[C,F] = -T_cf h^2 / H^3,  A[C,C] += T_cf h^2 / H^3.
"""
import numpy as np


def harm(a, b):
    return 2.0 * a * b / (a + b)


class CompositeOperator:
    def __init__(self, geom, field, boxes):
        cfg = geom.BASE64
        self.cfg = cfg
        n, H, h = cfg.base_n, cfg.H, cfg.h
        bc_full = field.beta_grid(boxes, n)
        bf_full = field.beta_grid(boxes, cfg.fine_n)
        self.bc_full = bc_full
        x0, x1, y0, y1, z0, z1 = cfg.patch_box
        bf = bf_full[x0:x1, y0:y1, z0:z1]
        act = np.ones((n, n, n), dtype=bool)
        (fx0, fx1), (fy0, fy1), (fz0, fz1) = cfg.footprint
        act[fx0:fx1, fy0:fy1, fz0:fz1] = False
        self.active = act
        n_c = int(act.sum())
        cid = np.full((n, n, n), -1, dtype=np.int64)
        cid[act] = np.arange(n_c)
        ps = cfg.patch_shape
        fid = n_c + np.arange(int(np.prod(ps)), dtype=np.int64).reshape(ps)
        self.n_c, self.N = n_c, n_c + fid.size
        self.vol = np.concatenate([np.full(n_c, H ** 3), np.full(fid.size, h ** 3)])
        rows, cols, vals = [], [], []

        def add(r, c, v):
            rows.append(r.ravel()); cols.append(c.ravel()); vals.append(np.broadcast_to(v, r.shape).ravel())

        # same-level faces
        for ids, beta, d, live in ((cid, bc_full, H, act), (fid, bf, h, np.ones(ps, dtype=bool))):
            for ax in range(3):
                lo = [slice(None)] * 3
                hi = [slice(None)] * 3
                lo[ax], hi[ax] = slice(None, -1), slice(1, None)
                lo, hi = tuple(lo), tuple(hi)
                ok = live[lo] & live[hi]
                p, q = ids[lo][ok], ids[hi][ok]
                t = harm(beta[lo][ok], beta[hi][ok]) / d ** 2
                add(p, p, t); add(q, q, t); add(p, q, -t); add(q, p, -t)
        # Dirichlet faces x = 0, x = 1 (coarse cells only: the patch is interior)
        for side in (0, n - 1):
            sl = (side, slice(None), slice(None))
            ok = act[sl]
            p = cid[sl][ok]
            add(p, p, 2.0 * bc_full[sl][ok] / H ** 2)
        # coarse-fine subfaces on the six patch faces
        lo_c = (fx0, fy0, fz0)
        hi_c = (fx1, fy1, fz1)
        for ax in range(3):
            for side in (0, 1):
                fsl = [slice(None)] * 3
                fsl[ax] = 0 if side == 0 else ps[ax] - 1
                fine_ids = fid[tuple(fsl)]                       # 2D (transverse fine indices)
                beta_f = bf[tuple(fsl)]
                c_idx = lo_c[ax] - 1 if side == 0 else hi_c[ax]
                csl = [slice(lo_c[a], hi_c[a]) for a in range(3)]
                csl[ax] = c_idx
                c2 = cid[tuple(csl)]
                b2 = bc_full[tuple(csl)]
                assert (c2 >= 0).all()
                c_rep = np.repeat(np.repeat(c2, 2, axis=0), 2, axis=1)   # parent of each fine subface
                b_rep = np.repeat(np.repeat(b2, 2, axis=0), 2, axis=1)
                tcf = harm(beta_f, b_rep) / (1.5 * h)
                add(fine_ids, fine_ids, tcf / h)
                add(fine_ids, c_rep, -tcf / h)
                add(c_rep, c_rep, tcf * h ** 2 / H ** 3)
                add(c_rep, fine_ids, -tcf * h ** 2 / H ** 3)
        self.rows = np.concatenate(rows)
        self.cols = np.concatenate(cols)
        self.vals = np.concatenate(vals).astype(np.float64)
        self.fid = fid

    def self_check(self):
        """D A is symmetric (h^3 A[F,C] == H^3 A[C,F] on every subface included), entry by entry up to
        rounding, and every row of A sums to a non-negative number. Returns the largest relative
        asymmetry."""
        w = self.vals * self.vol[self.rows]
        key = self.rows * self.N + self.cols
        keyt = self.cols * self.N + self.rows
        # merge duplicates (diagonal and off-diagonal sums) before comparing
        k1, inv1 = np.unique(key, return_inverse=True)
        s1 = np.bincount(inv1, weights=w)
        k2, inv2 = np.unique(keyt, return_inverse=True)
        s2 = np.bincount(inv2, weights=w)
        assert np.array_equal(k1, k2), "sparsity pattern of D A is not symmetric"
        asym = float(np.max(np.abs(s1 - s2) / np.maximum(np.abs(s1), 1e-300)))
        rowsum = np.bincount(self.rows, weights=self.vals, minlength=self.N)
        assert rowsum.min() > -1e-6 * np.abs(self.vals).max(), "a row of A has a negative sum"
        return asym

    def dirichlet_rhs(self):
        """Right-hand side of u = 1 on x = 0, u = 0 on x = 1, no source (A-form)."""
        n, H = self.cfg.base_n, self.cfg.H
        f0 = np.zeros((n, n, n))
        f0[0] = 2.0 * self.bc_full[0] / H ** 2
        return self.pack(f0, np.zeros(self.cfg.patch_shape))

    def k_eff(self, x):
        """(flux through x = 0, flux through x = 1) of the solution x of the Dirichlet problem:
        sum over the coarse cells P on the face of H^2 * 2 beta_P (g - u_P) / H, signed into the domain."""
        n, H = self.cfg.base_n, self.cfg.H
        u0 = np.zeros((n, n, n))
        u0[self.active] = x[:self.n_c]
        k_in = float(np.sum(2.0 * self.bc_full[0] * H * (1.0 - u0[0])))
        k_out = float(np.sum(2.0 * self.bc_full[-1] * H * u0[-1]))
        return k_in, k_out

    def csr(self):
        import scipy.sparse as sp
        return sp.csr_matrix((self.vals, (self.rows, self.cols)), shape=(self.N, self.N))

    def pack(self, u0, u1):
        return np.concatenate([u0[self.active], u1.ravel()])

    def apply(self, x):
        return np.bincount(self.rows, weights=self.vals * x[self.cols], minlength=self.N)

    def rho2(self, f, x):
        """||f - A x||_V / ||f||_V with ||v||_V^2 = sum_i V_i v_i^2 (float64, explicit sums)."""
        r = f - self.apply(x)
        return float(np.sqrt(np.sum(self.vol * r * r)) / np.sqrt(np.sum(self.vol * f * f)))

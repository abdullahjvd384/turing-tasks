"""One-off patch: turn solution/evidence/comparator.py into the two-substate (dynamic disorder) comparator."""
import sys

p = sys.argv[1]
s = open(p, encoding="utf-8").read()
i0 = s.index("    def nll(self, th, grad=True):")
i1 = s.index("    def functions(self, th):")
NEW_NLL = '''    def _kernel(self, U, a, s, d, u, gk, shift, K):
        """Kernel table on the data bins for one substate (SG rates a B(+-dU), symmetrised by detailed balance)."""
        M, dt, X = self.M, self.dt, self.x
        dU_ = U[1:] - U[:-1]
        bp, dbp = bern(dU_)
        bm, dbm = bern(-dU_)
        r, dr = srat(dU_)
        diag = np.zeros(M)
        diag[:-1] -= a * bp
        diag[1:] -= a * bm
        S = np.diag(diag) + np.diag(a * r, 1) + np.diag(a * r, -1)
        R = np.exp(0.5 * (U[:, None] - U[None, :]))
        Bk = dt * S[None, :, :] + 1j * u[:, None, None] * np.diag(X)[None, :, :]
        lam, V = np.linalg.eig(Bk)
        Vi = np.linalg.inv(V)
        E = np.matmul(V * np.exp(lam)[:, None, :], Vi)
        phi = gk[:, None, None] * E * R[None, :, :]
        cc = np.zeros((self.N // 2 + 1, M, M), complex)
        cc[: K + 1] = np.conj(phi * shift[:, None, None])
        pk = np.fft.irfft(cc, n=self.N, axis=0) * (self.N / self.P)
        return dict(Kb=np.ascontiguousarray(pk[d["ub"]]), bp=bp, dbp=dbp, bm=bm, dbm=dbm, r=r, dr=dr, R=R,
                    lam=lam, V=V, Vi=Vi, phi=phi, a=a)

    def _adjoint(self, c, W, d, s, u, gk, shift, K):
        """dlogL w.r.t. U, the rates a and s for one substate, from W = dlogL/dKb."""
        M, dt = self.M, self.dt
        Wf = np.zeros((self.N, M, M))
        Wf[d["ub"]] = W
        Zh = np.fft.fft(Wf, axis=0)[: K + 1] * (2.0 / self.P)
        Zh[0] *= 0.5
        Z = Zh * shift[:, None, None]
        ZP = Z * c["phi"]
        Y = np.real(ZP.sum(axis=0))
        ds = np.sum(np.real(ZP.sum(axis=(1, 2))) * (-s * u * u))
        dU = 0.5 * (Y.sum(axis=1) - Y.sum(axis=0))
        Zt = Z * gk[:, None, None] * c["R"][None, :, :]
        lam = c["lam"]
        el = np.exp(lam)
        dl = lam[:, :, None] - lam[:, None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            Phi = (el[:, :, None] - el[:, None, :]) / dl
        small = np.abs(dl) < 1e-10
        if small.any():
            Phi = np.where(small, np.exp(0.5 * (lam[:, :, None] + lam[:, None, :])), Phi)
        ViT = np.swapaxes(c["Vi"], 1, 2)
        VT = np.swapaxes(c["V"], 1, 2)
        H = np.matmul(np.matmul(VT, Zt), ViT) * Phi
        Gam = dt * np.real(np.matmul(np.matmul(ViT, H), VT)).sum(axis=0)
        gd = np.diag(Gam)
        go = np.diag(Gam, 1) + np.diag(Gam, -1)
        a = c["a"]
        da = go * c["r"] - gd[:-1] * c["bp"] - gd[1:] * c["bm"]
        ddU = go * a * c["dr"] - gd[:-1] * a * c["dbp"] + gd[1:] * a * c["dbm"]
        dU[1:] += ddU
        dU[:-1] -= ddU
        return dU, da, ds

    def nll(self, th, grad=True):
        """theta = [RBF coefficients + linear term | log-D nodes | log lam | log k12 | log k21 | log s]"""
        c = th[: self.nG]
        lD = th[self.nG: self.nG + self.nD]
        llam, lk12, lk21, ls = th[-4:]
        s, lam_, k12, k21 = np.exp(ls), np.exp(llam), np.exp(lk12), np.exp(lk21)
        G = self.BG @ c
        a = np.exp(self.BD @ lD) / self.h ** 2
        M, X = self.M, self.x
        K = min(int(np.ceil(7.0 / max(s, self.smin) * self.P / (2 * np.pi))), self.N // 2 - 1)
        u = 2 * np.pi * np.arange(K + 1) / self.P
        gk = np.exp(-0.5 * s * s * u * u)
        shift = np.exp(-1j * u * self.y0)
        P2, pst = switch_matrix(k12, k21, self.dt)
        total = 0.0
        dG = np.zeros(M)
        dA = np.zeros(M - 1)
        dlam = 0.0
        dls = 0.0
        dPsum = np.zeros((2, 2))
        dpst = np.zeros(2)
        for d in self.dat:
            U = G - d["F"] / self.kT * X
            c0 = self._kernel(U, a, s, d, u, gk, shift, K)
            c1 = self._kernel(U, a * lam_, s, d, u, gk, shift, K)
            pi0 = np.exp(-(U - U.min()))
            pi0 /= pi0.sum()
            W0 = np.zeros_like(c0["Kb"])
            W1 = np.zeros_like(c1["Kb"])
            dP = np.zeros((2, 2))
            v0 = np.zeros((2, M))
            total += fwd_bwd_par(c0["Kb"], c1["Kb"], P2, d["bidx"], d["starts"], d["lens"], np.outer(pst, pi0),
                                 W0, W1, dP, v0, self.nthreads)
            if not grad:
                continue
            dU0, da0, ds0 = self._adjoint(c0, W0, d, s, u, gk, shift, K)
            dU1, da1, ds1 = self._adjoint(c1, W1, d, s, u, gk, shift, K)
            dU = dU0 + dU1
            dls += ds0 + ds1
            dA += da0 + da1 * lam_
            dlam += np.sum(da1 * a) * lam_
            vpi = pst @ v0
            dU += -pi0 * vpi + pi0 * np.sum(pi0 * vpi)
            dpst += v0 @ pi0
            dPsum += dP
            dG += dU
        d2D = self.DD @ lD
        val = -total + self.ridge * np.sum(c[:-1] ** 2) + np.sum(d2D ** 2)
        if not grad:
            return val
        gsw = np.zeros(2)
        for idx in range(2):
            e = 1e-6
            kp, kq = [k12, k21], [k12, k21]
            kp[idx] *= np.exp(e)
            kq[idx] *= np.exp(-e)
            Pp, sp = switch_matrix(kp[0], kp[1], self.dt)
            Pq, sq = switch_matrix(kq[0], kq[1], self.dt)
            gsw[idx] = np.sum(dPsum * (Pp - Pq) / (2 * e)) + np.sum(dpst * (sp - sq) / (2 * e))
        gc = -(self.BG.T @ dG)
        gc[:-1] += 2 * self.ridge * c[:-1]
        glD = -(self.BD.T @ (dA * a)) + 2 * self.DD.T @ d2D
        return val, np.concatenate([gc, glD, [-dlam, -gsw[0], -gsw[1], -dls * s]])

'''
s = s[:i0] + NEW_NLL + s[i1:]
s = s.replace("    def n_par(self):\n        return self.nG + self.nD + 1", "    def n_par(self):\n        return self.nG + self.nD + 4")
i0 = s.index("def chain_mfpt(m, th, F, qs, qe):")
i1 = s.index("def load(d, hidden):")
NEW_CHAIN = '''def chain_mfpt(m, th, F, qs, qe):
    """Mean first-passage time (ms) of the fitted two-substate Scharfetter-Gummel chain at force F from q_start to
    q_end (cells with centre below q_end transient, stationary substate at the start), interpolated at q_start."""
    c = th[: m.nG]
    lD = th[m.nG: m.nG + m.nD]
    lam_, k12, k21 = np.exp(th[-4]), np.exp(th[-3]), np.exp(th[-2])
    U = m.BG @ c - F / m.kT * m.x
    a = np.exp(m.BD @ lD) / m.h ** 2
    dU = U[1:] - U[:-1]
    M = m.M
    ne = int(np.sum(m.x < qe))
    Qs = []
    for sc in (1.0, lam_):
        up, dn = sc * a * bern(dU)[0], sc * a * bern(-dU)[0]
        Q = np.zeros((M, M))
        i = np.arange(M - 1)
        Q[i, i + 1] = up
        Q[i + 1, i] = dn
        Q[i, i] -= up
        Q[i + 1, i + 1] -= dn
        Qs.append(Q[:ne, :ne])
    I = np.eye(ne)
    A = np.block([[Qs[0] - k12 * I, k12 * I], [k21 * I, Qs[1] - k21 * I]])
    T = np.linalg.solve(A, -np.ones(2 * ne))
    p1 = k21 / (k12 + k21)
    return float(p1 * np.interp(qs, m.x[:ne], T[:ne]) + (1 - p1) * np.interp(qs, m.x[:ne], T[ne:]))


'''
s = s[:i0] + NEW_CHAIN + s[i1:]
reps = [
    ("    return np.concatenate([c, np.log(0.5) * np.ones(m.nD), [np.log(s)]])",
     "    return np.concatenate([c, np.log(0.3) * np.ones(m.nD), [np.log(3.0), np.log(1 / 500.0), np.log(1 / 500.0),\n                                                            np.log(s)]])"),
    ("        bounds = [(None, None)] * (len(th0) - 1) + [(th0[-1], th0[-1])]",
     "        bounds = [(None, None)] * (len(th0) - 4) + [(np.log(1 / 12.0), np.log(12.0)), (np.log(1e-5), np.log(0.05)),\n"
     "                                                    (np.log(1e-5), np.log(0.05)), (th0[-1], th0[-1])]"),
    ("from estimate import _fwd_bwd as fwd_bwd_par  # noqa: E402  (the forward-backward loop over frames)",
     "from estimate import _fwd_bwd as fwd_bwd_par, switch_matrix  # noqa: E402  (generic forward-backward loop, 2x2 switching)"),
    ("G(q)      = Gaussian radial-basis expansion (centres every 0.5 nm, width 0.6 nm) plus a linear term",
     "G(q)      = Gaussian radial-basis expansion (centres every 0.5 nm, width 0.6 nm) plus a linear term\n"
     "disorder  = two substates (diffusivity factors 1 and lam), switching between frames (closed-form 2x2 matrix)"),
    ("    \"\"\"Least-squares RBF fit to the pooled histogram free energy; D = 0.5 everywhere; the given s.\"\"\"",
     "    \"\"\"Least-squares RBF fit to the pooled histogram free energy; D = 0.3, lam = 3, holding times 500 ms; the given s.\"\"\""),
]
for a, b in reps:
    assert a in s, a[:70]
    s = s.replace(a, b)
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched")

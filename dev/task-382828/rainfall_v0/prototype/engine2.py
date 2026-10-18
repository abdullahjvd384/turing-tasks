"""Fast engine: x_t = s_t W_t, W iid GPD(xi); log s_t = sum of up to 3 independent Markov-jump
components (hold w.p. q, else redraw from a law on a lattice)."""
import numpy as np
from numba import njit


@njit(cache=True)
def emis_all(x, lev, xi):
    """P = exp(logf - rowmax), rowmax, D1 = d logf/d xi, D2 = d2 logf/d xi2"""
    n = x.size
    M = lev.size
    P = np.empty((n, M))
    D1 = np.empty((n, M))
    D2 = np.empty((n, M))
    mxs = np.empty(n)
    c = 1.0 / xi + 1.0
    es = np.exp(-lev)
    for t in range(n):
        mx = -1e300
        for m in range(M):
            z = x[t] * es[m]
            L = np.log1p(xi * z)
            w = z / (1.0 + xi * z)
            v = -lev[m] - c * L
            P[t, m] = v
            if v > mx:
                mx = v
            D1[t, m] = L / (xi * xi) - c * w
            D2[t, m] = -2.0 * L / (xi * xi * xi) + 2.0 * w / (xi * xi) + c * w * w
        mxs[t] = mx
        for m in range(M):
            P[t, m] = np.exp(P[t, m] - mx)
    return P, mxs, D1, D2


@njit(cache=True)
def _fwd(A, out, K1, K2, K3, q1, q2, q3, p1, p2, p3, tmp):
    """out = A T, T = T1 x T2 x T3, T_c = q I + (1-q) 1 pi^T.  A is flat [i*K2*K3 + j*K3 + k]."""
    K23 = K2 * K3
    if K1 > 1 and q1 < 1.0:
        for jk in range(K23):
            s = 0.0
            for i in range(K1):
                s += A[i * K23 + jk]
            s *= (1.0 - q1)
            for i in range(K1):
                tmp[i * K23 + jk] = q1 * A[i * K23 + jk] + s * p1[i]
    else:
        for u in range(K1 * K23):
            tmp[u] = A[u]
    if K2 > 1 and q2 < 1.0:
        for i in range(K1):
            for k in range(K3):
                s = 0.0
                b0 = i * K23 + k
                for j in range(K2):
                    s += tmp[b0 + j * K3]
                s *= (1.0 - q2)
                for j in range(K2):
                    out[b0 + j * K3] = q2 * tmp[b0 + j * K3] + s * p2[j]
    else:
        for u in range(K1 * K23):
            out[u] = tmp[u]
    if K3 > 1 and q3 < 1.0:
        for ij in range(K1 * K2):
            s = 0.0
            b0 = ij * K3
            for k in range(K3):
                s += out[b0 + k]
            s *= (1.0 - q3)
            for k in range(K3):
                out[b0 + k] = q3 * out[b0 + k] + s * p3[k]


@njit(cache=True)
def _bwd(V, out, K1, K2, K3, q1, q2, q3, p1, p2, p3, tmp):
    """out = T V"""
    K23 = K2 * K3
    if K1 > 1:
        for jk in range(K23):
            s = 0.0
            for i in range(K1):
                s += p1[i] * V[i * K23 + jk]
            s *= (1.0 - q1)
            for i in range(K1):
                tmp[i * K23 + jk] = q1 * V[i * K23 + jk] + s
    else:
        for u in range(K1 * K23):
            tmp[u] = V[u]
    if K2 > 1:
        for i in range(K1):
            for k in range(K3):
                s = 0.0
                b0 = i * K23 + k
                for j in range(K2):
                    s += p2[j] * tmp[b0 + j * K3]
                s *= (1.0 - q2)
                for j in range(K2):
                    out[b0 + j * K3] = q2 * tmp[b0 + j * K3] + s
    else:
        for u in range(K1 * K23):
            out[u] = tmp[u]
    if K3 > 1:
        for ij in range(K1 * K2):
            s = 0.0
            b0 = ij * K3
            for k in range(K3):
                s += p3[k] * out[b0 + k]
            s *= (1.0 - q3)
            for k in range(K3):
                out[b0 + k] = q3 * out[b0 + k] + s


@njit(cache=True)
def level_index(K1, K2, K3, r1, r2, r3):
    idx = np.empty(K1 * K2 * K3, dtype=np.int64)
    u = 0
    for i in range(K1):
        for j in range(K2):
            for k in range(K3):
                idx[u] = r1 * i + r2 * j + r3 * k
                u += 1
    return idx


@njit(cache=True, error_model='numpy')
def loglik(P, mxs, idx, K1, K2, K3, q1, q2, q3, p1, p2, p3):
    n = P.shape[0]
    NS = K1 * K2 * K3
    a = np.empty(NS)
    b = np.empty(NS)
    tmp = np.empty(NS)
    ll = 0.0
    for t in range(n):
        if t == 0:
            u = 0
            for i in range(K1):
                for j in range(K2):
                    for k in range(K3):
                        b[u] = p1[i] * p2[j] * p3[k]
                        u += 1
        else:
            _fwd(a, b, K1, K2, K3, q1, q2, q3, p1, p2, p3, tmp)
        s = 0.0
        for u in range(NS):
            v = b[u] * P[t, idx[u]]
            a[u] = v
            s += v
        inv = 1.0 / s
        for u in range(NS):
            a[u] *= inv
        ll += np.log(s) + mxs[t]
    return ll


@njit(cache=True, error_model='numpy')
def estep(P, mxs, D1, D2, idx, K1, K2, K3, q1, q2, q3, p1, p2, p3):
    """Returns loglik, d/dxi and complete-data d2/dxi2 of the expected emission log-lik,
    N1,N2,N3 (expected draws per lattice value), S (expected holds per component)."""
    n = P.shape[0]
    NS = K1 * K2 * K3
    K23 = K2 * K3
    F = np.empty((n, NS))
    a = np.empty(NS)
    b = np.empty(NS)
    tmp = np.empty(NS)
    ll = 0.0
    for t in range(n):
        if t == 0:
            u = 0
            for i in range(K1):
                for j in range(K2):
                    for k in range(K3):
                        b[u] = p1[i] * p2[j] * p3[k]
                        u += 1
        else:
            _fwd(a, b, K1, K2, K3, q1, q2, q3, p1, p2, p3, tmp)
        s = 0.0
        for u in range(NS):
            v = b[u] * P[t, idx[u]]
            a[u] = v
            s += v
        inv = 1.0 / s
        for u in range(NS):
            a[u] *= inv
            F[t, u] = a[u]
        ll += np.log(s) + mxs[t]
    N1 = np.zeros(K1)
    N2 = np.zeros(K2)
    N3 = np.zeros(K3)
    S = np.zeros(3)
    g = 0.0
    h = 0.0
    beta = np.ones(NS)
    V = np.empty(NS)
    Tb = np.empty(NS)
    A = np.empty(NS)
    A2 = np.empty(NS)
    for t in range(n - 1, -1, -1):
        s = 0.0
        for u in range(NS):
            s += F[t, u] * beta[u]
        inv = 1.0 / s
        for u in range(NS):
            gm = F[t, u] * beta[u] * inv
            m = idx[u]
            g += gm * D1[t, m]
            h += gm * D2[t, m]
        if t == 0:
            u = 0
            for i in range(K1):
                for j in range(K2):
                    for k in range(K3):
                        gm = F[t, u] * beta[u] * inv
                        N1[i] += gm
                        N2[j] += gm
                        N3[k] += gm
                        u += 1
            break
        for u in range(NS):
            V[u] = P[t, idx[u]] * beta[u]
            A[u] = F[t - 1, u]
        _fwd(A, A2, K1, K2, K3, q1, q2, q3, p1, p2, p3, tmp)
        z = 0.0
        for u in range(NS):
            z += A2[u] * V[u]
        zi = 1.0 / z
        # component 1
        if K1 > 1:
            _fwd(A, A2, K1, K2, K3, 1.0, q2, q3, p1, p2, p3, tmp)
            st = 0.0
            for jk in range(K23):
                sm = 0.0
                for i in range(K1):
                    sm += A2[i * K23 + jk]
                    st += A2[i * K23 + jk] * V[i * K23 + jk]
                sm *= (1.0 - q1) * zi
                for i in range(K1):
                    N1[i] += p1[i] * sm * V[i * K23 + jk]
            S[0] += q1 * st * zi
        if K2 > 1:
            _fwd(A, A2, K1, K2, K3, q1, 1.0, q3, p1, p2, p3, tmp)
            st = 0.0
            for i in range(K1):
                for k in range(K3):
                    b0 = i * K23 + k
                    sm = 0.0
                    for j in range(K2):
                        sm += A2[b0 + j * K3]
                        st += A2[b0 + j * K3] * V[b0 + j * K3]
                    sm *= (1.0 - q2) * zi
                    for j in range(K2):
                        N2[j] += p2[j] * sm * V[b0 + j * K3]
            S[1] += q2 * st * zi
        if K3 > 1:
            _fwd(A, A2, K1, K2, K3, q1, q2, 1.0, p1, p2, p3, tmp)
            st = 0.0
            for ij in range(K1 * K2):
                b0 = ij * K3
                sm = 0.0
                for k in range(K3):
                    sm += A2[b0 + k]
                    st += A2[b0 + k] * V[b0 + k]
                sm *= (1.0 - q3) * zi
                for k in range(K3):
                    N3[k] += p3[k] * sm * V[b0 + k]
            S[2] += q3 * st * zi
        _bwd(V, Tb, K1, K2, K3, q1, q2, q3, p1, p2, p3, tmp)
        s2 = 0.0
        for u in range(NS):
            s2 += Tb[u]
        sc = NS / s2
        for u in range(NS):
            beta[u] = Tb[u] * sc
    return ll, g, h, N1, N2, N3, S

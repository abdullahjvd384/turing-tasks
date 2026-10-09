#!/usr/bin/env python3
"""Exact upper-tail probabilities of the largest eigenvalue for real white
Wishart W_p(n, I) and real MANOVA (Roy's largest root) ensembles.

Method: de Bruijn's integration identity turns P(all eigenvalues < x) into a
Pfaffian of a skew-symmetric matrix whose entries are double integrals
  a_ij = 2 g(alpha_j, alpha_i) - G(alpha_i) G(alpha_j),
  g(alpha, beta) = int_0^x t^(alpha-1) w(t) G_beta(t) dt,
with G an incomplete gamma (Wishart) or incomplete beta (MANOVA) function.
g is computed by exact recursions (Chiani 2014 / 2016).  Everything runs in
high-precision decimal arithmetic, so 1 - CDF is accurate even at 1e-14.
The CDF is normalised as sqrt(det A(x) / det A(full support)).
"""
import argparse
import json
from decimal import Decimal, getcontext
from functools import lru_cache

HALF = Decimal(1) / 2


def dec_pi():
    getcontext().prec += 2
    three = Decimal(3)
    lasts, t, s, n, na, d, da = 0, three, 3, 1, 0, 0, 24
    while s != lasts:
        lasts = s
        n, na = n + na, na + 8
        d, da = d + da, da + 32
        t = (t * n) / d
        s += t
    getcontext().prec -= 2
    return +s


def gamma_hi(s, PI):
    """Gamma for positive integer or half-integer s (Decimal)."""
    if s == s.to_integral_value():
        r = Decimal(1)
        k = Decimal(1)
        while k < s:
            r *= k
            k += 1
        return r
    r = PI.sqrt()
    k = HALF
    while k < s:
        r *= k
        k += 1
    return r


def lower_gamma(s, x, eps):
    """gamma(s, x) by the positive series x^s e^-x sum x^k/(s)_{k+1}."""
    if x == 0:
        return Decimal(0)
    term = 1 / s
    tot = term
    k = 0
    while True:
        k += 1
        term = term * x / (s + k)
        tot += term
        if term < tot * eps:
            break
    return (x ** s) * (-x).exp() * tot


def inc_beta_series(s, d, x, eps):
    """B_x(s, d) via x^s (1-x)^d / s * sum (s+d)_k/(s+1)_k x^k (x <= 1/2)."""
    if x == 0:
        return Decimal(0)
    term = Decimal(1)
    tot = term
    k = 0
    while True:
        term = term * (s + d + k) / (s + 1 + k) * x
        k += 1
        tot += term
        if term < tot * eps:
            break
    return (x ** s) * ((1 - x) ** d) / s * tot


def det(M):
    n = len(M)
    A = [row[:] for row in M]
    sign = 1
    res = Decimal(1)
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(A[r][c]))
        if A[piv][c] == 0:
            return Decimal(0)
        if piv != c:
            A[c], A[piv] = A[piv], A[c]
            sign = -sign
        pv = A[c][c]
        res *= pv
        for r in range(c + 1, n):
            f = A[r][c] / pv
            if f != 0:
                Ar, Ac = A[r], A[c]
                for k in range(c + 1, n):
                    Ar[k] -= f * Ac[k]
    return res * sign


def pfaff_matrix(alphas, G, Q, denom):
    """Skew matrix (augmented if odd) of de Bruijn integrals."""
    half_case = alphas[0] != alphas[0].to_integral_value()

    @lru_cache(maxsize=None)
    def g(a, b):
        if half_case:
            if b == HALF:
                if a == HALF:
                    return G(HALF) ** 2 / 2
                return G(a) * G(HALF) - g(HALF, a)
        else:
            if b == 1:
                return (G(a) - Q(a)) / denom(Decimal(1))
        return ((b - 1) * g(a, b - 1) - Q(a + b - 1)) / denom(b)

    p = len(alphas)
    Gs = [G(a) for a in alphas]
    size = p + (p % 2)
    A = [[Decimal(0)] * size for _ in range(size)]
    for i in range(p):
        for j in range(i + 1, p):
            v = 2 * g(alphas[j], alphas[i]) - Gs[i] * Gs[j]
            A[i][j] = v
            A[j][i] = -v
    if p % 2:
        for i in range(p):
            A[i][p] = Gs[i]
            A[p][i] = -Gs[i]
    return A


def cdf_wishart(p, n, x, PI, eps):
    a = Decimal(n - p - 1) / 2
    alphas = [a + i for i in range(1, p + 1)]
    u = Decimal(x) / 2  # substitute t = 2u -> weight u^(alpha-1) e^-u

    def mk(full):
        cg = {}

        def G(s):
            key = ('g', s)
            if key not in cg:
                cg[key] = gamma_hi(s, PI) if full else lower_gamma(s, u, eps)
            return cg[key]

        def Q(s):  # int_0^u t^(s-1) e^(-2t) dt = 2^-s gamma(s, 2u)
            key = ('q', s)
            if key not in cg:
                val = gamma_hi(s, PI) if full else lower_gamma(s, 2 * u, eps)
                cg[key] = val / (Decimal(2) ** s)
            return cg[key]

        return pfaff_matrix(alphas, G, Q, lambda b: Decimal(1))

    dx = det(mk(False))
    df = det(mk(True))
    return (dx / df).sqrt()


def cdf_manova(p, m, n, x, PI, eps):
    a = Decimal(m - p - 1) / 2
    b = Decimal(n - p - 1) / 2
    c = b + 1
    alphas = [a + i for i in range(1, p + 1)]
    xx = Decimal(str(x))

    def beta_full(s, d):
        return gamma_hi(s, PI) * gamma_hi(d, PI) / gamma_hi(s + d, PI)

    def inc_beta(s, d):
        if xx <= HALF:
            return inc_beta_series(s, d, xx, eps)
        return beta_full(s, d) - inc_beta_series(d, s, 1 - xx, eps)

    def mk(full):
        cg = {}

        def G(s):
            key = ('g', s)
            if key not in cg:
                cg[key] = beta_full(s, c) if full else inc_beta(s, c)
            return cg[key]

        def Q(s):  # int_0^x t^(s-1) (1-t)^(2b+1) dt = B_x(s, 2c)
            key = ('q', s)
            if key not in cg:
                cg[key] = beta_full(s, 2 * c) if full else inc_beta(s, 2 * c)
            return cg[key]

        return pfaff_matrix(alphas, G, Q, lambda beta: beta + b)

    dx = det(mk(False))
    df = det(mk(True))
    return (dx / df).sqrt()


def tail(inst, prec=200):
    getcontext().prec = prec
    PI = dec_pi()
    eps = Decimal(10) ** (-(prec + 5))
    ens = inst['ensemble']
    p = int(inst['p'])
    x = inst['x']
    if ens == 'wishart':
        F = cdf_wishart(p, int(inst['n']), Decimal(str(x)), PI, eps)
    elif ens == 'manova':
        F = cdf_manova(p, int(inst['m']), int(inst['n']), x, PI, eps)
    else:
        raise ValueError(ens)
    return 1 - F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--instances', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--prec', type=int, default=250)
    args = ap.parse_args()
    with open(args.instances, encoding='utf-8') as f:
        insts = json.load(f)
    out = {}
    for inst in insts:
        out[inst['id']] = float(tail(inst, args.prec))
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(out, f, indent=1)


if __name__ == '__main__':
    main()

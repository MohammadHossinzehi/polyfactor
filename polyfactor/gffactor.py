"""Factorisation of univariate polynomials over GF(p).

Pipeline (the classical one, as in von zur Gathen & Gerhard ch. 14):

1. ``gf_sqf_list``   square-free decomposition, including the
                     characteristic-p twist where ``f' = 0``.
2. ``gf_ddf``        distinct-degree factorisation: split a square-free
                     polynomial into products of irreducibles of equal degree
                     using ``gcd(f, x^(p^i) - x)``.
3. ``gf_edf``        equal-degree splitting (Cantor-Zassenhaus), with the
                     trace map for p = 2.

``gf_berlekamp`` is a second, independent route from square-free to
irreducible factors via the Berlekamp subalgebra (the null space of Q - I).
The two are cross-checked against each other in the test-suite.
"""

from __future__ import annotations

import random
from typing import List, Optional, Tuple

from .gfpoly import (
    Poly, deg, gf_add, gf_deriv, gf_gcd, gf_monic, gf_mul, gf_norm, gf_pow_mod,
    gf_pth_root, gf_quo, gf_rem, gf_sub,
)

X: Poly = [0, 1]
Factor = Tuple[Poly, int]


# ---------------------------------------------------------------------------
# Square-free decomposition
# ---------------------------------------------------------------------------

def gf_sqf_list(f: Poly, p: int) -> List[Factor]:
    """Return ``[(g, m), ...]`` with ``monic(f) = prod g^m``, each ``g``
    square-free, monic, non-constant and pairwise coprime."""
    _, f = gf_monic(f, p)
    if deg(f) < 1:
        return []
    out: List[Factor] = []
    df = gf_deriv(f, p)
    if not df:
        # f(x) = g(x^p) = g(x)^p over the prime field
        return [(g, m * p) for g, m in gf_sqf_list(gf_pth_root(f, p), p)]
    c = gf_gcd(f, df, p)
    w = gf_quo(f, c, p)
    i = 1
    while deg(w) > 0:
        y = gf_gcd(w, c, p)
        z = gf_quo(w, y, p)
        if deg(z) > 0:
            out.append((z, i))
        i += 1
        w = y
        c = gf_quo(c, y, p)
    if deg(c) > 0:
        # whatever is left has multiplicity divisible by p
        out.extend((g, m * p) for g, m in gf_sqf_list(gf_pth_root(c, p), p))
    return out


# ---------------------------------------------------------------------------
# Distinct-degree factorisation
# ---------------------------------------------------------------------------

def gf_ddf(f: Poly, p: int) -> List[Tuple[Poly, int]]:
    """For monic square-free ``f`` return ``[(g_d, d), ...]`` where ``g_d``
    is the product of all irreducible factors of degree ``d``."""
    out: List[Tuple[Poly, int]] = []
    g = list(f)
    h = list(X)
    i = 1
    while 2 * i <= deg(g):
        h = gf_pow_mod(h, p, g, p)              # x^(p^i) mod g
        d = gf_gcd(g, gf_sub(h, X, p), p)
        if deg(d) > 0:
            out.append((d, i))
            g = gf_quo(g, d, p)
            h = gf_rem(h, g, p)
        i += 1
    if deg(g) > 0:
        out.append((g, deg(g)))
    return out


# ---------------------------------------------------------------------------
# Equal-degree factorisation (Cantor-Zassenhaus)
# ---------------------------------------------------------------------------

def _random_poly(n: int, p: int, rng: random.Random) -> Poly:
    while True:
        a = gf_norm([rng.randrange(p) for _ in range(n)], p)
        if deg(a) > 0:
            return a


def _trace_map(a: Poly, d: int, f: Poly, p: int) -> Poly:
    """``a + a^2 + a^4 + ... + a^(2^(d-1)) mod f`` (used when p = 2)."""
    t = gf_rem(a, f, p)
    acc = list(t)
    for _ in range(d - 1):
        t = gf_rem(gf_mul(t, t, p), f, p)
        acc = gf_add(acc, t, p)
    return acc


def gf_edf(f: Poly, d: int, p: int, rng: Optional[random.Random] = None) -> List[Poly]:
    """Split monic square-free ``f`` whose irreducible factors all have
    degree ``d`` into those factors (Las Vegas, expected polynomial time)."""
    rng = rng or random.Random(0)
    n = deg(f)
    if n <= d:
        return [f]
    while True:
        a = _random_poly(n, p, rng)
        g = gf_gcd(a, f, p)
        if deg(g) <= 0:
            if p == 2:
                b = _trace_map(a, d, f, p)
            else:
                b = gf_sub(gf_pow_mod(a, (p ** d - 1) // 2, f, p), [1], p)
            g = gf_gcd(b, f, p)
        if 0 < deg(g) < n:
            return gf_edf(g, d, p, rng) + gf_edf(gf_quo(f, g, p), d, p, rng)


def gf_cantor_zassenhaus(f: Poly, p: int, rng: Optional[random.Random] = None) -> List[Poly]:
    """Irreducible factors of a monic square-free polynomial."""
    rng = rng or random.Random(0)
    out: List[Poly] = []
    for g, d in gf_ddf(f, p):
        out.extend(gf_edf(g, d, p, rng))
    return out


# ---------------------------------------------------------------------------
# Berlekamp
# ---------------------------------------------------------------------------

def nullspace_mod_p(rows: List[List[int]], p: int) -> List[List[int]]:
    """Basis of ``{v : M v = 0}`` over GF(p) for the matrix given by rows."""
    m = [list(r) for r in rows]
    nrows = len(m)
    ncols = len(m[0]) if m else 0
    pivots = []
    r = 0
    for c in range(ncols):
        piv = next((i for i in range(r, nrows) if m[i][c] % p), None)
        if piv is None:
            continue
        m[r], m[piv] = m[piv], m[r]
        inv = pow(m[r][c], -1, p)
        m[r] = [(x * inv) % p for x in m[r]]
        for i in range(nrows):
            if i != r and m[i][c]:
                k = m[i][c]
                m[i] = [(x - k * y) % p for x, y in zip(m[i], m[r])]
        pivots.append(c)
        r += 1
        if r == nrows:
            break
    free = [c for c in range(ncols) if c not in pivots]
    basis = []
    for fc in free:
        v = [0] * ncols
        v[fc] = 1
        for i, pc in enumerate(pivots):
            v[pc] = (-m[i][fc]) % p
        basis.append(v)
    return basis


def berlekamp_matrix(f: Poly, p: int) -> List[List[int]]:
    """Row ``i`` holds the coefficients of ``x^(i*p) mod f``."""
    n = deg(f)
    xp = gf_pow_mod(X, p, f, p)
    rows = []
    cur: Poly = [1]
    for _ in range(n):
        rows.append(cur + [0] * (n - len(cur)))
        cur = gf_rem(gf_mul(cur, xp, p), f, p)
    return rows


def berlekamp_subalgebra(f: Poly, p: int) -> List[Poly]:
    """Basis of ``{v : v^p = v mod f}``.  Its dimension equals the number of
    distinct irreducible factors of the square-free polynomial ``f``."""
    n = deg(f)
    Q = berlekamp_matrix(f, p)
    # v^p mod f = sum_i v_i Q[i]; we need v (Q - I) = 0, i.e. (Q - I)^T v = 0
    M = [[(Q[i][j] - (1 if i == j else 0)) % p for i in range(n)] for j in range(n)]
    return [gf_norm(v, p) for v in nullspace_mod_p(M, p)]


def gf_berlekamp(f: Poly, p: int, rng: Optional[random.Random] = None,
                 small_prime: int = 97) -> List[Poly]:
    """Irreducible factors of a monic square-free polynomial via Berlekamp.

    For ``p <= small_prime`` the classical deterministic sweep over
    ``gcd(u, v - s)`` for all ``s`` in GF(p) is used.  For larger primes the
    sweep is replaced by random elements of the subalgebra raised to
    ``(p-1)/2`` (the Berlekamp / Cantor-Zassenhaus hybrid).
    """
    if deg(f) <= 1:
        return [f] if deg(f) == 1 else []
    basis = berlekamp_subalgebra(f, p)
    k = len(basis)
    factors = [f]
    if k == 1:
        return factors
    nonconst = [v for v in basis if deg(v) > 0]
    if p <= small_prime:
        for v in nonconst:
            for s in range(p):
                vs = gf_sub(v, [s], p)
                nxt = []
                for u in factors:
                    if deg(u) <= 1:
                        nxt.append(u)
                        continue
                    g = gf_gcd(u, vs, p)
                    if 0 < deg(g) < deg(u):
                        nxt.extend([g, gf_quo(u, g, p)])
                    else:
                        nxt.append(u)
                factors = nxt
                if len(factors) == k:
                    return factors
        raise AssertionError("Berlekamp sweep failed to separate factors")
    rng = rng or random.Random(0)
    while len(factors) < k:
        # combine the *whole* basis (constants included) so that the images
        # of v in the CRT components are independent and uniform
        v: Poly = []
        for b in basis:
            k_b = rng.randrange(p)          # one scalar per basis vector
            v = gf_add(v, [(k_b * c) % p for c in b], p)
        nxt = []
        for u in factors:
            if deg(u) <= 1:
                nxt.append(u)
                continue
            w = gf_sub(gf_pow_mod(v, (p - 1) // 2, u, p), [1], p)
            g = gf_gcd(u, w, p)
            if 0 < deg(g) < deg(u):
                nxt.extend([g, gf_quo(u, g, p)])
            else:
                nxt.append(u)
        factors = nxt
    return factors


# ---------------------------------------------------------------------------
# Public driver, irreducibility and counting
# ---------------------------------------------------------------------------

def _poly_key(g: Poly):
    return (len(g), list(reversed(g)))


def gf_factor(f, p: int, method: str = "cz", seed: int = 0) -> Tuple[int, List[Factor]]:
    """Complete factorisation ``f = lc * prod g^m`` over GF(p).

    ``method`` is ``"cz"`` (Cantor-Zassenhaus) or ``"berlekamp"``.
    Factors are monic and sorted by degree then coefficients.
    """
    if p < 2:
        raise ValueError("p must be a prime >= 2")
    f = gf_norm(f, p)
    if not f:
        raise ValueError("cannot factor the zero polynomial")
    lc, f = gf_monic(f, p)
    rng = random.Random(seed)
    splitter = {"cz": gf_cantor_zassenhaus, "berlekamp": gf_berlekamp}[method]
    out: List[Factor] = []
    for g, m in gf_sqf_list(f, p):
        out.extend((h, m) for h in splitter(g, p, rng))
    out.sort(key=lambda t: (_poly_key(t[0]), t[1]))
    return lc, out


def _prime_factors(n: int) -> List[int]:
    out, d = [], 2
    while d * d <= n:
        if n % d == 0:
            out.append(d)
            while n % d == 0:
                n //= d
        d += 1
    if n > 1:
        out.append(n)
    return out


def gf_is_irreducible(f, p: int) -> bool:
    """Rabin's test: ``f`` of degree n is irreducible iff
    ``x^(p^n) = x mod f`` and ``gcd(x^(p^(n/q)) - x, f) = 1`` for every
    prime ``q | n``."""
    f = gf_monic(gf_norm(f, p), p)[1]
    n = deg(f)
    if n < 1:
        return False
    if n == 1:
        return True
    for q in _prime_factors(n):
        h = X
        for _ in range(n // q):
            h = gf_pow_mod(h, p, f, p)
        if deg(gf_gcd(f, gf_sub(h, X, p), p)) > 0:
            return False
    h = X
    for _ in range(n):
        h = gf_pow_mod(h, p, f, p)
    return gf_rem(gf_sub(h, X, p), f, p) == []


def _mobius(n: int) -> int:
    ps = _prime_factors(n)
    m = n
    for q in ps:
        m //= q
        if m % q == 0:
            return 0
    return -1 if len(ps) % 2 else 1


def count_irreducible(n: int, p: int) -> int:
    """Number of monic irreducible polynomials of degree n over GF(p),
    by Gauss's formula ``(1/n) * sum_{d|n} mu(d) p^(n/d)``."""
    total = sum(_mobius(d) * p ** (n // d) for d in range(1, n + 1) if n % d == 0)
    return total // n

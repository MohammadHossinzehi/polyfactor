"""Polynomials with integer (and, internally, rational) coefficients.

Same representation as :mod:`polyfactor.gfpoly`: lowest degree first, no
trailing zeros, ``[]`` is zero.  Coefficients are Python ints, so there is
no overflow to worry about anywhere in the integer pipeline.
"""

from __future__ import annotations

from fractions import Fraction
from math import gcd, isqrt
from typing import List, Optional, Sequence, Tuple

from .gfpoly import Poly, deg, trim


def z_add(a: Poly, b: Poly) -> Poly:
    if len(a) < len(b):
        a, b = b, a
    out = list(a)
    for i, c in enumerate(b):
        out[i] += c
    return trim(out)


def z_sub(a: Poly, b: Poly) -> Poly:
    return z_add(a, [-c for c in b])


def z_mul(a: Sequence, b: Sequence) -> list:
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                out[i + j] += x * y
    return trim(out)


def z_prod(polys) -> Poly:
    out: Poly = [1]
    for g in polys:
        out = z_mul(out, g)
    return out


def z_pow(a: Poly, e: int) -> Poly:
    out: Poly = [1]
    for _ in range(e):
        out = z_mul(out, a)
    return out


def z_scale(a: Poly, k: int) -> Poly:
    return trim([c * k for c in a])


def z_deriv(a: Sequence) -> list:
    return trim([i * a[i] for i in range(1, len(a))])


def z_eval(a: Sequence, x):
    acc = 0
    for c in reversed(a):
        acc = acc * x + c
    return acc


def content(a: Poly) -> int:
    g = 0
    for c in a:
        g = gcd(g, c)
    return g


def primitive(a: Poly) -> Tuple[int, Poly]:
    """Return ``(c, pp)`` with ``a = c * pp``, ``pp`` primitive and with a
    positive leading coefficient (so ``c`` carries the sign)."""
    if not a:
        return 0, []
    c = content(a)
    if a[-1] < 0:
        c = -c
    return c, [x // c for x in a]


def z_divexact(a: Poly, b: Poly) -> Optional[Poly]:
    """Return ``q`` with ``a = q * b`` in Z[x], or ``None`` if no such ``q``.

    Bails out at the first coefficient that is not divisible, which makes
    this the cheap rejection test used by Zassenhaus recombination.
    """
    if not b:
        raise ZeroDivisionError
    if not a:
        return []
    if len(a) < len(b):
        return None
    r = list(a)
    lc = b[-1]
    db = len(b) - 1
    q = [0] * (len(a) - db)
    for i in range(len(a) - len(b), -1, -1):
        c, rem = divmod(r[i + db], lc)
        if rem:
            return None
        q[i] = c
        if c:
            for j in range(len(b)):
                r[i + j] -= c * b[j]
    if any(r[:db]):
        return None
    return trim(q)


def sym_mod(c: int, m: int) -> int:
    """Symmetric residue in ``(-m/2, m/2]``."""
    c %= m
    return c - m if c > m // 2 else c


def z_sym(a: Sequence[int], m: int) -> Poly:
    return trim([sym_mod(c, m) for c in a])


# --- rational helpers (used only for gcd / square-free in characteristic 0)

def _q_divmod(a: List[Fraction], b: List[Fraction]):
    r = list(a)
    db = len(b) - 1
    if len(a) < len(b):
        return [], trim(r)
    q = [Fraction(0)] * (len(a) - db)
    for i in range(len(a) - len(b), -1, -1):
        c = r[i + db] / b[-1]
        q[i] = c
        if c:
            for j in range(len(b)):
                r[i + j] -= c * b[j]
    return trim(q), trim(r[:db])


def _to_z(a: List[Fraction]) -> Poly:
    """Clear denominators and return the primitive integer associate."""
    if not a:
        return []
    den = 1
    for c in a:
        den = den * c.denominator // gcd(den, c.denominator)
    return primitive([int(c * den) for c in a])[1]


def _q_gcd(a: List[Fraction], b: List[Fraction]) -> List[Fraction]:
    """Monic gcd over Q (``gcd(a, 0) = monic(a)``)."""
    while b:
        a, b = b, _q_divmod(a, b)[1]
    if not a:
        return []
    return [c / a[-1] for c in a]


def _q_sub(a, b):
    n = max(len(a), len(b))
    out = [Fraction(0)] * n
    for i, x in enumerate(a):
        out[i] += x
    for i, x in enumerate(b):
        out[i] -= x
    return trim(out)


def _q_deriv(a):
    return trim([i * a[i] for i in range(1, len(a))])


def z_gcd(a: Poly, b: Poly) -> Poly:
    """Primitive gcd in Z[x] with positive leading coefficient (contents
    are ignored).  Euclid over Q followed by Gauss's lemma."""
    g = _q_gcd([Fraction(x) for x in a], [Fraction(x) for x in b])
    return _to_z(g)


def z_sqf_list(f: Poly) -> List[Tuple[Poly, int]]:
    """Yun's square-free decomposition in characteristic zero.

    Returns ``[(g, i), ...]`` with ``primitive(f) = prod g^i``; every ``g``
    is primitive, square-free, has a positive leading coefficient, and the
    ``g`` are pairwise coprime.  The recurrence is run over Q and each
    output is mapped back to Z[x] by Gauss's lemma.
    """
    _, f = primitive(f)
    if deg(f) < 1:
        return []
    F = [Fraction(x) for x in f]
    dF = _q_deriv(F)
    a0 = _q_gcd(F, dF)
    B = _q_divmod(F, a0)[0]
    C = _q_divmod(dF, a0)[0]
    D = _q_sub(C, _q_deriv(B))
    out = []
    i = 1
    while len(B) > 1:
        A = _q_gcd(B, D)
        B = _q_divmod(B, A)[0]
        C = _q_divmod(D, A)[0]
        D = _q_sub(C, _q_deriv(B))
        g = _to_z(A)
        if deg(g) > 0:
            out.append((g, i))
        i += 1
    return out


def mignotte_bound(f: Poly) -> int:
    """An integer ``B`` such that every coefficient of every factor of ``f``
    in Z[x] has absolute value at most ``B``.

    Uses ``|g|_inf <= 2^(deg f) * ||f||_2`` (Mignotte), with the 2-norm
    rounded up to an integer.
    """
    n = deg(f)
    norm2 = isqrt(sum(c * c for c in f)) + 1
    return (1 << n) * norm2

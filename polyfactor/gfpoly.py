"""Dense univariate polynomial arithmetic over the prime field GF(p).

Representation
--------------
A polynomial is a Python list of ints, lowest degree first, with every
coefficient reduced into ``range(p)`` and no trailing zeros.  The zero
polynomial is the empty list ``[]`` and has degree ``-1``.

    [3, 0, 1]   ->   x^2 + 3

Keeping the representation this boring is deliberate: every routine in the
package can be read, printed and compared with ``==`` without a wrapper
class getting in the way.
"""

from __future__ import annotations

from typing import List, Tuple

Poly = List[int]


def trim(a: Poly) -> Poly:
    """Drop trailing zero coefficients in place and return ``a``."""
    while a and a[-1] == 0:
        a.pop()
    return a


def deg(a: Poly) -> int:
    return len(a) - 1


def gf_norm(a, p: int) -> Poly:
    """Reduce an arbitrary integer coefficient list into canonical form."""
    return trim([c % p for c in a])


def gf_add(a: Poly, b: Poly, p: int) -> Poly:
    if len(a) < len(b):
        a, b = b, a
    out = list(a)
    for i, c in enumerate(b):
        out[i] = (out[i] + c) % p
    return trim(out)


def gf_sub(a: Poly, b: Poly, p: int) -> Poly:
    n = max(len(a), len(b))
    out = [0] * n
    for i, c in enumerate(a):
        out[i] = c
    for i, c in enumerate(b):
        out[i] = (out[i] - c) % p
    return trim(out)


def gf_neg(a: Poly, p: int) -> Poly:
    return [(-c) % p for c in a]


def gf_scale(a: Poly, k: int, p: int) -> Poly:
    k %= p
    if k == 0:
        return []
    return trim([(c * k) % p for c in a])


def gf_mul(a: Poly, b: Poly, p: int) -> Poly:
    if not a or not b:
        return []
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x == 0:
            continue
        for j, y in enumerate(b):
            out[i + j] += x * y
    return gf_norm(out, p)


def gf_divmod(a: Poly, b: Poly, p: int) -> Tuple[Poly, Poly]:
    """Euclidean division ``a = q*b + r`` with ``deg r < deg b``."""
    if not b:
        raise ZeroDivisionError("polynomial division by zero")
    if len(a) < len(b):
        return [], list(a)
    inv = pow(b[-1], -1, p)
    r = list(a)
    db = len(b) - 1
    q = [0] * (len(a) - db)
    for i in range(len(a) - len(b), -1, -1):
        c = (r[i + db] * inv) % p
        q[i] = c
        if c:
            for j in range(len(b)):
                r[i + j] = (r[i + j] - c * b[j]) % p
    return trim(q), trim(r[:db])


def gf_rem(a: Poly, b: Poly, p: int) -> Poly:
    return gf_divmod(a, b, p)[1]


def gf_quo(a: Poly, b: Poly, p: int) -> Poly:
    """Exact quotient; raises if ``b`` does not divide ``a``."""
    q, r = gf_divmod(a, b, p)
    if r:
        raise ArithmeticError("inexact polynomial division")
    return q


def gf_monic(a: Poly, p: int) -> Tuple[int, Poly]:
    """Return ``(lc, a / lc)``.  The zero polynomial maps to ``(0, [])``."""
    if not a:
        return 0, []
    lc = a[-1]
    if lc == 1:
        return 1, list(a)
    return lc, gf_scale(a, pow(lc, -1, p), p)


def gf_gcd(a: Poly, b: Poly, p: int) -> Poly:
    """Monic greatest common divisor (``gcd(0, 0) = 0``)."""
    while b:
        a, b = b, gf_rem(a, b, p)
    return gf_monic(a, p)[1]


def gf_gcdex(a: Poly, b: Poly, p: int) -> Tuple[Poly, Poly, Poly]:
    """Extended Euclid: return ``(g, s, t)`` with ``s*a + t*b = g`` monic."""
    r0, r1 = list(a), list(b)
    s0, s1 = [1], []
    t0, t1 = [], [1]
    while r1:
        q, r = gf_divmod(r0, r1, p)
        r0, r1 = r1, r
        s0, s1 = s1, gf_sub(s0, gf_mul(q, s1, p), p)
        t0, t1 = t1, gf_sub(t0, gf_mul(q, t1, p), p)
    if not r0:
        return [], [], []
    inv = pow(r0[-1], -1, p)
    return gf_scale(r0, inv, p), gf_scale(s0, inv, p), gf_scale(t0, inv, p)


def gf_pow_mod(a: Poly, e: int, f: Poly, p: int) -> Poly:
    """``a^e mod f`` by square-and-multiply."""
    result: Poly = [1]
    base = gf_rem(a, f, p)
    while e:
        if e & 1:
            result = gf_rem(gf_mul(result, base, p), f, p)
        e >>= 1
        if e:
            base = gf_rem(gf_mul(base, base, p), f, p)
    return gf_rem(result, f, p)


def gf_deriv(a: Poly, p: int) -> Poly:
    return trim([(i * a[i]) % p for i in range(1, len(a))])


def gf_eval(a: Poly, x: int, p: int) -> int:
    acc = 0
    for c in reversed(a):
        acc = (acc * x + c) % p
    return acc


def gf_compose_mod(a: Poly, b: Poly, f: Poly, p: int) -> Poly:
    """``a(b(x)) mod f`` by Horner's rule."""
    acc: Poly = []
    for c in reversed(a):
        acc = gf_rem(gf_add(gf_mul(acc, b, p), [c] if c else [], p), f, p)
    return acc


def gf_prod(polys, p: int) -> Poly:
    out: Poly = [1]
    for g in polys:
        out = gf_mul(out, g, p)
    return out


def gf_pth_root(a: Poly, p: int) -> Poly:
    """Inverse of Frobenius for a polynomial whose derivative vanishes.

    Over the prime field every coefficient satisfies ``c^p = c``, so if
    ``a(x) = b(x^p)`` then ``a = b^p`` and the root is simply ``b``.
    """
    if any(a[i] for i in range(len(a)) if i % p):
        raise ValueError("polynomial is not a p-th power")
    return trim([a[i] for i in range(0, len(a), p)])

"""Factorisation over the integers: Hensel lifting + Zassenhaus recombination.

For a primitive square-free ``f`` in Z[x]:

1. pick a prime ``p`` that does not divide ``lc(f)`` and keeps ``f mod p``
   square-free; among a few such primes keep the one giving the fewest
   modular factors (fewer factors = cheaper recombination);
2. factor ``f mod p`` with Cantor-Zassenhaus;
3. lift that factorisation to ``p^l`` with multifactor Hensel lifting,
   where ``p^l > 2 * |lc(f)| * B`` and ``B`` is the Mignotte bound;
4. recombine: try subsets of the lifted factors of increasing size, with the
   trailing-coefficient test as a cheap filter and exact trial division as
   the final word.

Step 4 is exponential in the worst case (Swinnerton-Dyer polynomials are
the classic example and are in the test-suite); everything else is
polynomial time.
"""

from __future__ import annotations

from itertools import combinations
from typing import Dict, List, Optional, Tuple

from .gffactor import gf_cantor_zassenhaus
from .gfpoly import (
    Poly, deg, gf_deriv, gf_gcd, gf_gcdex, gf_monic, gf_mul, gf_norm, gf_prod,
    gf_divmod,
)
from .zpoly import (
    mignotte_bound, primitive, sym_mod, z_divexact, z_mul, z_sqf_list, z_sub,
    z_sym, z_prod,
)

Factor = Tuple[Poly, int]


def _primes():
    n = 3
    while True:
        if all(n % d for d in range(2, int(n ** 0.5) + 1)):
            yield n
        n += 2


def choose_prime(f: Poly, tries: int = 5) -> Tuple[int, List[Poly]]:
    """Return ``(p, monic factors of f mod p)`` minimising the factor count."""
    best: Optional[Tuple[int, List[Poly]]] = None
    found = 0
    for p in _primes():
        if f[-1] % p == 0:
            continue
        fp = gf_norm(f, p)
        if deg(gf_gcd(fp, gf_deriv(fp, p), p)) > 0:
            continue
        facs = gf_cantor_zassenhaus(gf_monic(fp, p)[1], p)
        if best is None or len(facs) < len(best[1]):
            best = (p, facs)
        found += 1
        if found >= tries or len(facs) == 1:
            break
    assert best is not None
    return best


# ---------------------------------------------------------------------------
# Hensel lifting
# ---------------------------------------------------------------------------

def hensel_step_lift(f: Poly, g: Poly, h: Poly, p: int, l: int) -> Tuple[Poly, Poly]:
    """Lift ``f = g*h (mod p)`` to ``f = G*H (mod p^l)``.

    ``g`` must be monic, ``gcd(g, h) = 1`` mod p and ``lc(h) = lc(f)``.
    This is linear (p-adic) lifting: one extra digit per iteration, with the
    Bezout cofactors ``s, t`` computed once modulo ``p``.
    """
    one, s, t = gf_gcdex(g, h, p)
    if one != [1]:
        raise ValueError("Hensel lifting needs coprime factors mod p")
    G = list(g)
    H = list(h)
    H[-1] = f[-1]                     # keep lc(H) = lc(f) exactly
    pk = p
    m = p ** l
    for _ in range(1, l):
        diff = [c % m for c in z_sub(f, z_mul(G, H))]
        e = gf_norm([c // pk for c in diff], p)
        if e:
            q, r = gf_divmod(gf_mul(t, e, p), g, p)
            dG = r
            dH = gf_norm([a + b for a, b in _zip_pad(gf_mul(s, e, p), gf_mul(q, h, p))], p)
            G = _add_scaled(G, dG, pk)
            H = _add_scaled(H, dH, pk)
        pk *= p
    G = [c % m for c in G]
    H = [c % m for c in H]
    return G, H


def _zip_pad(a, b):
    n = max(len(a), len(b))
    return zip(a + [0] * (n - len(a)), b + [0] * (n - len(b)))


def _add_scaled(a: Poly, b: Poly, k: int) -> Poly:
    out = list(a) + [0] * max(0, len(b) - len(a))
    for i, c in enumerate(b):
        out[i] += k * c
    return out


def hensel_lift(f: Poly, factors: List[Poly], p: int, l: int) -> List[Poly]:
    """Multifactor lifting by divide and conquer.

    ``factors`` are monic, pairwise coprime mod ``p`` and satisfy
    ``f = lc(f) * prod(factors) (mod p)``.  Returns monic polynomials with
    coefficients in ``[0, p^l)`` whose product times ``lc(f)`` is ``f``
    modulo ``p^l``.
    """
    m = p ** l
    if len(factors) == 1:
        inv = pow(f[-1], -1, m)
        return [[(c * inv) % m for c in f]]
    k = len(factors) // 2
    g = gf_prod(factors[:k], p)
    h = gf_norm([f[-1] * c for c in gf_prod(factors[k:], p)], p)
    G, H = hensel_step_lift(f, g, h, p, l)
    return hensel_lift(G, factors[:k], p, l) + hensel_lift(H, factors[k:], p, l)


# ---------------------------------------------------------------------------
# Recombination
# ---------------------------------------------------------------------------

def zassenhaus(f: Poly, trace: Optional[Dict] = None) -> List[Poly]:
    """Irreducible factors of a primitive, square-free ``f`` with positive
    leading coefficient."""
    n = deg(f)
    if n <= 1:
        return [f]
    if f[0] == 0:                     # x | f, and only once (square-free)
        rest = f[1:]
        return [[0, 1]] + (zassenhaus(rest, trace) if deg(rest) > 0 else [])
    p, modular = choose_prime(f)
    if trace is not None:
        trace.setdefault("primes", []).append(p)
        trace.setdefault("modular_factors", []).append(len(modular))
    if len(modular) == 1:
        return [f]
    bound = 2 * abs(f[-1]) * mignotte_bound(f) + 1
    l, m = 1, p
    while m <= bound:
        l += 1
        m *= p
    lifted = hensel_lift(f, modular, p, l)
    if trace is not None:
        trace.setdefault("lift_exponent", []).append(l)

    result: List[Poly] = []
    lcf = f[-1]
    remaining = list(lifted)
    tested = 0
    s = 1
    while 2 * s <= len(remaining):
        hit = None
        for subset in combinations(range(len(remaining)), s):
            # trailing coefficient test: cheap necessary condition
            c0 = lcf
            for i in subset:
                c0 = (c0 * remaining[i][0]) % m
            c0 = sym_mod(c0, m)
            if c0 == 0 or (lcf * f[0]) % c0:
                continue
            tested += 1
            cand = z_sym(_mod_prod([remaining[i] for i in subset], lcf, m), m)
            g = primitive(cand)[1]
            q = z_divexact(f, g)
            if q is not None:
                hit = (subset, g, q)
                break
        if hit is None:
            s += 1
            continue
        subset, g, q = hit
        result.append(g)
        f = q
        lcf = f[-1]
        remaining = [u for i, u in enumerate(remaining) if i not in subset]
    if deg(f) > 0:
        result.append(primitive(f)[1])
    if trace is not None:
        trace["subsets_tested"] = trace.get("subsets_tested", 0) + tested
    return result


def _mod_prod(polys: List[Poly], lc: int, m: int) -> Poly:
    out = [lc % m]
    for g in polys:
        out = [c % m for c in z_mul(out, g)]
    return out


# ---------------------------------------------------------------------------
# Public driver
# ---------------------------------------------------------------------------

def _key(g: Poly):
    return (len(g), [abs(c) for c in reversed(g)], list(reversed(g)))


def factor(f, trace: Optional[Dict] = None) -> Tuple[int, List[Factor]]:
    """Factor ``f`` in Z[x] into ``c * prod g_i^m_i``.

    Returns ``(c, [(g, m), ...])`` with ``c`` an integer (content with sign)
    and each ``g`` primitive, irreducible over Q and with a positive leading
    coefficient.
    """
    f = [int(c) for c in f]
    while f and f[-1] == 0:
        f.pop()
    if not f:
        raise ValueError("cannot factor the zero polynomial")
    c, pp = primitive(f)
    if deg(pp) < 1:
        return c, []
    out: List[Factor] = []
    for g, mult in z_sqf_list(pp):
        for h in zassenhaus(g, trace):
            out.append((h, mult))
    out.sort(key=lambda t: (_key(t[0]), t[1]))
    # Gauss's lemma pins the unit: make the product match exactly.
    prod = z_prod(z_pow_list(out))
    if [c * x for x in prod] != f:
        c = -c
    assert [c * x for x in prod] == f, "internal error: factors do not multiply back"
    return c, out


def z_pow_list(fs: List[Factor]):
    for g, m in fs:
        for _ in range(m):
            yield g


def is_irreducible(f) -> bool:
    """True iff ``f`` is irreducible in Q[x] (content is ignored)."""
    _, fs = factor(f)
    return len(fs) == 1 and fs[0][1] == 1

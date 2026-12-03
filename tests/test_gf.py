"""Tests for arithmetic and factorisation over GF(p).

The oracles here never reuse the code under test:
* irreducibility is checked by brute-force trial division by every monic
  polynomial of degree <= n/2;
* the number of irreducibles found by enumeration is compared with Gauss's
  formula;
* Cantor-Zassenhaus and Berlekamp must agree factor for factor.
"""

import itertools
import random
import unittest

from polyfactor.gffactor import (
    berlekamp_subalgebra, count_irreducible, gf_berlekamp, gf_cantor_zassenhaus,
    gf_ddf, gf_factor, gf_is_irreducible, gf_sqf_list,
)
from polyfactor.gfpoly import (
    deg, gf_divmod, gf_gcd, gf_gcdex, gf_mul, gf_norm, gf_pow_mod, gf_prod,
    gf_rem, gf_add,
)

PRIMES = [2, 3, 5, 7, 13]


def monic_polys(n, p):
    """Every monic polynomial of exact degree n over GF(p)."""
    for tail in itertools.product(range(p), repeat=n):
        yield list(tail) + [1]


def brute_irreducible(f, p):
    n = deg(f)
    if n < 1:
        return False
    for d in range(1, n // 2 + 1):
        for g in monic_polys(d, p):
            if not gf_divmod(f, g, p)[1]:
                return False
    return True


def expand(lc, factors, p):
    out = [lc]
    for g, m in factors:
        for _ in range(m):
            out = gf_mul(out, g, p)
    return out


def random_poly(rng, n, p):
    f = [rng.randrange(p) for _ in range(n)] + [rng.randrange(1, p)]
    return gf_norm(f, p)


class ArithmeticTests(unittest.TestCase):
    def test_divmod_identity(self):
        rng = random.Random(1)
        for p in PRIMES:
            for _ in range(200):
                a = random_poly(rng, rng.randrange(0, 12), p)
                b = random_poly(rng, rng.randrange(0, 6), p)
                q, r = gf_divmod(a, b, p)
                self.assertEqual(gf_add(gf_mul(q, b, p), r, p), a)
                self.assertLess(deg(r), deg(b))

    def test_gcdex_bezout(self):
        rng = random.Random(2)
        for p in PRIMES:
            for _ in range(100):
                a = random_poly(rng, rng.randrange(1, 9), p)
                b = random_poly(rng, rng.randrange(1, 9), p)
                g, s, t = gf_gcdex(a, b, p)
                self.assertEqual(gf_add(gf_mul(s, a, p), gf_mul(t, b, p), p), g)
                self.assertEqual(g, gf_gcd(a, b, p))
                self.assertEqual(g[-1], 1)

    def test_pow_mod_matches_repeated_multiplication(self):
        rng = random.Random(3)
        for p in PRIMES:
            f = random_poly(rng, 5, p)
            a = random_poly(rng, 4, p)
            acc = [1]
            for e in range(30):
                self.assertEqual(gf_pow_mod(a, e, f, p), gf_rem(acc, f, p))
                acc = gf_rem(gf_mul(acc, a, p), f, p)

    def test_division_by_zero(self):
        with self.assertRaises(ZeroDivisionError):
            gf_divmod([1, 1], [], 5)


class IrreducibilityTests(unittest.TestCase):
    def test_rabin_matches_brute_force_exhaustively(self):
        for p, nmax in [(2, 8), (3, 5), (5, 4), (7, 3)]:
            for n in range(1, nmax + 1):
                for f in monic_polys(n, p):
                    self.assertEqual(gf_is_irreducible(f, p), brute_irreducible(f, p),
                                     msg=f"p={p} f={f}")

    def test_gauss_count_matches_enumeration(self):
        for p, nmax in [(2, 9), (3, 6), (5, 4), (7, 3)]:
            for n in range(1, nmax + 1):
                found = sum(1 for f in monic_polys(n, p) if gf_is_irreducible(f, p))
                self.assertEqual(found, count_irreducible(n, p), msg=f"p={p} n={n}")

    def test_known_counts(self):
        # OEIS A001037 (binary irreducibles): 2, 1, 2, 3, 6, 9, 18, 30, 56, 99
        self.assertEqual([count_irreducible(n, 2) for n in range(1, 11)],
                         [2, 1, 2, 3, 6, 9, 18, 30, 56, 99])


class FactorTests(unittest.TestCase):
    def check_factorization(self, f, p, method):
        lc, fs = gf_factor(f, p, method=method)
        self.assertEqual(expand(lc, fs, p), gf_norm(f, p))
        polys = [g for g, _ in fs]
        self.assertEqual(len({tuple(g) for g in polys}), len(polys), "repeated factor")
        for g in polys:
            self.assertEqual(g[-1], 1)
            # brute force where it is affordable, Rabin's test otherwise
            if p ** (deg(g) // 2) <= 5000:
                self.assertTrue(brute_irreducible(g, p), msg=f"{g} mod {p}")
            else:
                self.assertTrue(gf_is_irreducible(g, p), msg=f"{g} mod {p}")
        return lc, fs

    def test_random_polynomials_both_methods_agree(self):
        rng = random.Random(4)
        for p in PRIMES + [31, 101]:
            for _ in range(25):
                f = random_poly(rng, rng.randrange(1, 13), p)
                a = self.check_factorization(f, p, "cz")
                b = self.check_factorization(f, p, "berlekamp")
                self.assertEqual(a, b)

    def test_high_multiplicity_and_pth_powers(self):
        # (x+1)^p * (x^2+x+1)^(2p) * x^3 has vanishing derivative pieces
        for p in [2, 3, 5]:
            f = gf_prod([[1, 1]] * p + [[1, 1, 1]] * (2 * p) + [[0, 1]] * 3, p)
            lc, fs = self.check_factorization(f, p, "cz")
            self.assertEqual(lc, 1)
            mult = {tuple(g): m for g, m in fs}
            self.assertEqual(mult[(0, 1)], 3)
            self.assertEqual(expand(1, fs, p), f)

    def test_x_power_minus_x_is_product_of_all_irreducibles(self):
        # x^(p^n) - x = product of all monic irreducibles of degree d | n
        for p, n in [(2, 4), (3, 3), (5, 2), (2, 6)]:
            f = [0] * (p ** n + 1)
            f[-1] = 1
            f[1] = p - 1
            _, fs = gf_factor(f, p)
            self.assertTrue(all(m == 1 for _, m in fs))
            by_deg = {}
            for g, _ in fs:
                by_deg[deg(g)] = by_deg.get(deg(g), 0) + 1
            expected = {d: count_irreducible(d, p) for d in range(1, n + 1) if n % d == 0}
            self.assertEqual(by_deg, expected)

    def test_ddf_groups_by_degree(self):
        rng = random.Random(5)
        p = 7
        irreducibles = {d: [g for g in monic_polys(d, p) if brute_irreducible(g, p)]
                        for d in (1, 2, 3)}
        for _ in range(20):
            chosen = []
            for d in (1, 2, 3):
                chosen += rng.sample(irreducibles[d], rng.randrange(0, 3))
            if not chosen:
                continue
            f = gf_prod(chosen, p)
            for g, d in gf_ddf(f, p):
                expect = gf_prod([h for h in chosen if deg(h) == d], p)
                self.assertEqual(g, expect)

    def test_berlekamp_dimension_counts_factors(self):
        rng = random.Random(6)
        for p in [2, 3, 5, 11]:
            for _ in range(20):
                f = random_poly(rng, rng.randrange(2, 10), p)
                for g, _ in gf_sqf_list(f, p):
                    k = len(berlekamp_subalgebra(g, p))
                    self.assertEqual(k, len(gf_cantor_zassenhaus(g, p)))

    def test_large_prime_uses_randomised_berlekamp(self):
        p = 1_000_003
        rng = random.Random(7)
        for _ in range(5):
            f = random_poly(rng, 8, p)
            for g, _ in gf_sqf_list(f, p):
                a = sorted(gf_berlekamp(g, p))
                b = sorted(gf_cantor_zassenhaus(g, p))
                self.assertEqual(a, b)

    def test_sqf_list_reconstructs(self):
        rng = random.Random(8)
        for p in PRIMES:
            for _ in range(40):
                parts = [random_poly(rng, rng.randrange(1, 4), p) for _ in range(3)]
                f = gf_prod([g for i, g in enumerate(parts) for _ in range(i + 1)], p)
                sq = gf_sqf_list(f, p)
                lc = f[-1]
                self.assertEqual(expand(lc, sq, p), f)
                for g, _ in sq:
                    dg = gf_norm([i * g[i] for i in range(1, len(g))], p)
                    self.assertEqual(gf_gcd(g, dg, p), [1], "factor is not square-free")
                for (g, _), (h, _) in itertools.combinations(sq, 2):
                    self.assertEqual(gf_gcd(g, h, p), [1], "factors are not coprime")

    def test_constants_and_errors(self):
        self.assertEqual(gf_factor([3], 5), (3, []))
        with self.assertRaises(ValueError):
            gf_factor([0, 0], 5)
        with self.assertRaises(ValueError):
            gf_factor([1, 1], 1)


if __name__ == "__main__":
    unittest.main()

"""Tests for factorisation over the integers.

Independent oracles used here:
* Kronecker's method (exhaustive search over interpolated divisors) decides
  irreducibility of small polynomials without any modular arithmetic;
* cyclotomic polynomials built by exact division give the known answer for
  ``x^n - 1``;
* uniqueness of factorisation: multiplying known irreducibles together and
  factoring must return exactly that multiset;
* optionally SymPy, when it happens to be installed.
"""

import itertools
import random
import unittest
from fractions import Fraction

from polyfactor import factor, is_irreducible
from polyfactor.gffactor import gf_factor
from polyfactor.gfpoly import deg, gf_norm
from polyfactor.zfactor import choose_prime, hensel_lift
from polyfactor.zpoly import (
    mignotte_bound, primitive, z_divexact, z_eval, z_mul, z_pow, z_prod,
    z_sqf_list,
)


# ---------------------------------------------------------------- oracles

def divisors(n):
    n = abs(n)
    ds = [d for d in range(1, n + 1) if n % d == 0]
    return ds + [-d for d in ds]


def interpolate(xs, ys):
    """Lagrange interpolation over Q; returns a coefficient list."""
    out = [Fraction(0)] * len(xs)
    for i, (xi, yi) in enumerate(zip(xs, ys)):
        basis = [Fraction(1)]
        den = Fraction(1)
        for j, xj in enumerate(xs):
            if j != i:
                basis = [Fraction(0)] + basis
                for k in range(len(basis) - 1):
                    basis[k] -= xj * basis[k + 1]
                den *= (xi - xj)
        for k in range(len(basis)):
            out[k] += yi * basis[k] / den
    while out and out[-1] == 0:
        out.pop()
    return out


def kronecker_reducible(f):
    """Decide reducibility of a primitive f over Z by Kronecker's method."""
    n = deg(f)
    if n <= 1:
        return False
    window = range(-8, 9)
    if any(z_eval(f, x) == 0 for x in window):
        return True
    for d in range(1, n // 2 + 1):
        pts = sorted(window, key=lambda x: (len(divisors(z_eval(f, x))), abs(x)))[:d + 1]
        choices = [divisors(z_eval(f, x)) for x in pts]
        for ys in itertools.product(*choices):
            g = interpolate(pts, ys)
            if len(g) != d + 1 or any(c.denominator != 1 for c in g):
                continue
            g = primitive([int(c) for c in g])[1]
            if z_divexact(f, g) is not None:
                return True
    return False


def cyclotomic(n, cache={}):
    if n not in cache:
        f = [-1] + [0] * (n - 1) + [1]
        for d in range(1, n):
            if n % d == 0:
                f = z_divexact(f, cyclotomic(d))
        cache[n] = f
    return cache[n]


def expand(unit, fs):
    out = [unit]
    for g, m in fs:
        out = z_mul(out, z_pow(g, m))
    return out


def random_poly(rng, n, span=3):
    while True:
        f = [rng.randint(-span, span) for _ in range(n)] + [rng.choice([1, 2, 3, -1, -2])]
        if f[0] != 0 or rng.random() < 0.2:
            return f


# ----------------------------------------------------------------- tests

class OracleSanity(unittest.TestCase):
    def test_kronecker_oracle_on_known_cases(self):
        self.assertFalse(kronecker_reducible([1, 0, 0, 0, 1]))         # x^4+1
        self.assertTrue(kronecker_reducible([4, 0, 0, 0, 1]))          # (x^2+2x+2)(x^2-2x+2)
        self.assertFalse(kronecker_reducible([1, 0, -10, 0, 1]))       # Swinnerton-Dyer S2
        self.assertTrue(kronecker_reducible([-1, 0, 4]))               # (2x-1)(2x+1)
        self.assertFalse(kronecker_reducible([-2, 0, 1]))              # x^2-2


class FactorBasics(unittest.TestCase):
    def test_small_examples(self):
        cases = {
            "x^2 - 1": ([-1, 0, 1], 1, [([-1, 1], 1), ([1, 1], 1)]),
            "6x^4+5x^3-13x^2-5x+6": ([6, -5, -13, 5, 6], 1,
                                     [([-1, 1, 1], 1), ([-6, -1, 6], 1)]),
            "-4x^3+4x": ([0, 4, 0, -4], -4, [([0, 1], 1), ([-1, 1], 1), ([1, 1], 1)]),
            "2x^2-8": ([-8, 0, 2], 2, [([-2, 1], 1), ([2, 1], 1)]),
            "x^4+4": ([4, 0, 0, 0, 1], 1, [([2, -2, 1], 1), ([2, 2, 1], 1)]),
        }
        for name, (f, unit, fs) in cases.items():
            with self.subTest(name):
                got = factor(f)
                self.assertEqual(got[0], unit)
                self.assertEqual(sorted(got[1]), sorted(fs))

    def test_constants(self):
        self.assertEqual(factor([7]), (7, []))
        self.assertEqual(factor([-3]), (-3, []))
        with self.assertRaises(ValueError):
            factor([0, 0])

    def test_multiplicities(self):
        f = z_prod([z_pow([-1, 1], 3), z_pow([1, 0, 1], 2), [0, 1], z_pow([3, 2], 4)])
        unit, fs = factor(z_mul([-5], f))
        self.assertEqual(unit, -5)
        mult = {tuple(g): m for g, m in fs}
        self.assertEqual(mult, {(-1, 1): 3, (1, 0, 1): 2, (0, 1): 1, (3, 2): 4})


class FactorAgainstOracles(unittest.TestCase):
    def test_cyclotomic_decomposition(self):
        for n in range(1, 41):
            f = [-1] + [0] * (n - 1) + [1]
            unit, fs = factor(f)
            self.assertEqual(unit, 1)
            expected = sorted((cyclotomic(d), 1) for d in range(1, n + 1) if n % d == 0)
            self.assertEqual(sorted(fs), expected, msg=f"x^{n}-1")

    def test_cyclotomics_are_irreducible(self):
        for n in [15, 21, 30, 35, 42, 60, 105]:
            self.assertTrue(is_irreducible(cyclotomic(n)), msg=f"Phi_{n}")

    def test_random_small_against_kronecker(self):
        rng = random.Random(11)
        for _ in range(150):
            f = primitive(random_poly(rng, rng.randrange(2, 6)))[1]
            unit, fs = factor(f)
            self.assertEqual(expand(unit, fs), f)
            for g, _ in fs:
                self.assertFalse(kronecker_reducible(g), msg=f"{g} from {f}")
            self.assertEqual(len(fs) == 1 and fs[0][1] == 1, not kronecker_reducible(f))

    def test_products_of_known_irreducibles(self):
        rng = random.Random(12)
        pool = []
        while len(pool) < 40:
            g = primitive(random_poly(rng, rng.randrange(1, 5), span=5))[1]
            if deg(g) >= 1 and not kronecker_reducible(g) and g not in pool:
                pool.append(g)
        for _ in range(60):
            chosen = rng.sample(pool, rng.randrange(1, 6))
            mult = [rng.choice([1, 1, 1, 2, 3]) for _ in chosen]
            f = z_prod(z_pow(g, m) for g, m in zip(chosen, mult))
            unit, fs = factor(f)
            self.assertEqual(expand(unit, fs), f)
            self.assertEqual(sorted(fs), sorted(zip(chosen, mult)))

    def test_swinnerton_dyer(self):
        # Irreducible over Z, yet split into linear and quadratic factors
        # modulo every prime: the worst case for recombination.
        s2 = [1, 0, -10, 0, 1]
        s3 = [576, 0, -960, 0, 352, 0, -40, 0, 1]
        for s in (s2, s3):
            self.assertTrue(is_irreducible(s))
            for p in [3, 5, 7, 11, 13, 17, 19, 23]:
                _, fs = gf_factor(s, p)
                self.assertTrue(all(deg(g) <= 2 for g, _ in fs), msg=f"p={p}")

    def test_x4_plus_1_reducible_mod_every_prime(self):
        f = [1, 0, 0, 0, 1]
        self.assertTrue(is_irreducible(f))
        for p in [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47]:
            _, fs = gf_factor(f, p)
            self.assertGreater(sum(m for _, m in fs), 1, msg=f"p={p}")

    def test_large_coefficients(self):
        a = [123456789, -987654321, 1]
        b = [-(10 ** 12) + 39, 0, 0, 7]
        c = [2 ** 61 - 1, 1]
        f = z_prod([a, b, c, c])
        unit, fs = factor(f)
        self.assertEqual(expand(unit, fs), f)
        self.assertIn((c, 2), fs)
        self.assertEqual(len(fs), 3)

    def test_wilkinson_like_product_of_many_linears(self):
        f = z_prod([[-k, 1] for k in range(1, 16)])
        unit, fs = factor(f)
        self.assertEqual(unit, 1)
        self.assertEqual(sorted(fs), sorted(([-k, 1], 1) for k in range(1, 16)))

    def test_nonmonic_rational_roots(self):
        f = z_prod([[-1, 2], [2, 3], [-5, 7], [1, 0, 1]])
        unit, fs = factor(f)
        self.assertEqual(unit, 1)
        self.assertEqual(sorted(fs), sorted([([-1, 2], 1), ([2, 3], 1), ([-5, 7], 1), ([1, 0, 1], 1)]))

    def test_against_sympy_if_available(self):
        try:
            import sympy
        except ImportError:
            self.skipTest("sympy not installed (optional cross-check)")
        x = sympy.symbols("x")
        rng = random.Random(13)
        for _ in range(60):
            parts = [random_poly(rng, rng.randrange(1, 5), span=9) for _ in range(rng.randrange(1, 4))]
            f = z_prod(parts)
            unit, fs = factor(f)
            sp = sympy.factor_list(sympy.Poly(list(reversed(f)), x))
            mine = sorted((tuple(g), m) for g, m in fs)
            theirs = []
            for g, m in sp[1]:
                cs = [int(c) for c in reversed(g.all_coeffs())]
                theirs.append((tuple(primitive(cs)[1]), m))
            self.assertEqual(mine, sorted(theirs))


class HenselAndSquarefree(unittest.TestCase):
    def test_hensel_lift_invariant(self):
        rng = random.Random(14)
        for _ in range(30):
            parts = [primitive(random_poly(rng, rng.randrange(1, 4)))[1] for _ in range(3)]
            f = z_prod(parts)
            if f[-1] < 0:
                f = [-c for c in f]
            if z_sqf_list(f) != [] and len(z_sqf_list(f)) == 1 and z_sqf_list(f)[0][1] == 1:
                p, mods = choose_prime(f)
                for l in (1, 2, 5, 9):
                    m = p ** l
                    lifted = hensel_lift(f, mods, p, l)
                    prod = [f[-1]]
                    for u in lifted:
                        self.assertEqual(u[-1] % m, 1)
                        prod = [c % m for c in z_mul(prod, u)]
                    self.assertEqual(prod, [c % m for c in f])
                    for u, v in zip(lifted, mods):
                        self.assertEqual(gf_norm(u, p), v)

    def test_yun_square_free(self):
        rng = random.Random(15)
        for _ in range(50):
            a, b, c = (primitive(random_poly(rng, rng.randrange(1, 4)))[1] for _ in range(3))
            f = z_prod([a, z_pow(b, 2), z_pow(c, 3)])
            sq = z_sqf_list(f)
            back = z_prod(z_pow(g, m) for g, m in sq)
            self.assertEqual(primitive(back)[1], primitive(f)[1])

    def test_mignotte_bound_holds(self):
        rng = random.Random(16)
        for _ in range(100):
            f = primitive(random_poly(rng, rng.randrange(2, 8), span=6))[1]
            B = mignotte_bound(f)
            for g, _ in factor(f)[1]:
                self.assertLessEqual(max(abs(c) for c in g), B)


if __name__ == "__main__":
    unittest.main()

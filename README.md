# polyfactor

Exact factorisation of univariate polynomials over the integers and over
prime fields GF(p), written from first principles in pure Python with zero
dependencies.

```text
$ python -m polyfactor "x^12 - 1"
(x - 1) * (x + 1) * (x^2 + 1) * (x^2 - x + 1) * (x^2 + x + 1) * (x^4 - x^2 + 1)

$ python -m polyfactor "6x^4 + 5x^3 - 13x^2 - 5x + 6"
(x^2 + x - 1) * (6*x^2 - x - 6)

$ python -m polyfactor "x^4 + 1" --mod 7
(x^2 + 3*x + 1) * (x^2 + 4*x + 1)   (mod 7)
```

## Why this exists

Factoring a polynomial looks like a high school exercise until the degree
passes four. Then there is no formula, guessing rational roots stops
working, and you need the machinery every computer algebra system ships
with: square free decomposition, factoring modulo a prime, lifting that
answer back up with Hensel's lemma, and recombining the pieces. That
pipeline is one of the great algorithmic stories of the twentieth century
(Berlekamp 1967, Zassenhaus 1969, Cantor and Zassenhaus 1981) and it is
also what sits underneath Reed Solomon decoders, cryptographic field
constructions and every `factor()` call in SymPy, Mathematica and PARI.

This repository implements the whole thing, end to end, in about 1200 lines
you can read in one sitting, and checks it against oracles that share no
code with it.

## What is in the box

| Module | What it does |
| --- | --- |
| `gfpoly.py` | Dense polynomial arithmetic over GF(p): division, monic gcd, extended Euclid, modular exponentiation, the p th root of a polynomial with vanishing derivative. |
| `gffactor.py` | Square free decomposition in characteristic p, distinct degree factorisation, Cantor Zassenhaus equal degree splitting (with the trace map for p = 2), Berlekamp's algorithm via the null space of Q minus I (deterministic sweep for small p, randomised for large p), Rabin's irreducibility test, Gauss's count of irreducibles. |
| `zpoly.py` | Integer polynomials: content and primitive part, exact division with early rejection, Yun's square free decomposition, the Mignotte coefficient bound. |
| `zfactor.py` | Prime selection, multifactor Hensel lifting by divide and conquer, Zassenhaus recombination with the trailing coefficient filter, and the public `factor()` driver. |
| `parse.py` | A small parser and pretty printer for expanded polynomials such as `3x^4 - 2*x^2 + x - 7`. |
| `__main__.py` | Command line interface. |

## How the integer algorithm works

For `f` in Z[x]:

1. **Content and square free part.** Pull out the integer content, then run
   Yun's algorithm so every remaining piece is square free. Multiplicities
   are remembered and reattached at the end.
2. **Pick a prime.** Try a handful of primes that do not divide the leading
   coefficient and keep `f mod p` square free. Keep the one that produces
   the fewest modular factors, because recombination cost is exponential in
   that number.
3. **Factor mod p.** Cantor Zassenhaus: distinct degree split using
   `gcd(f, x^(p^i) - x)`, then random equal degree splitting.
4. **Hensel lift.** Lift the factorisation from p to p^l where p^l exceeds
   twice the leading coefficient times the Mignotte bound, so every true
   factor appears with exact coefficients in the symmetric residue system.
   The lift splits the factor list in half recursively and lifts each two
   factor split digit by digit with Bezout cofactors computed once mod p.
5. **Recombine.** Try products of 1, 2, 3, ... lifted factors (times the
   leading coefficient). A candidate must pass the trailing coefficient
   test (its constant term divides `lc(f) * f(0)`) before paying for an
   exact trial division. Accepted factors are removed and the search
   continues on the cofactor.

Over GF(p) the same square free plus distinct degree plus equal degree
pipeline is exposed directly, with Berlekamp as a fully independent
alternative for step 3.

## Running it

Python 3.8 or newer, nothing to install.

```bash
git clone https://github.com/MohammadHossinzehi/polyfactor.git
cd polyfactor

python -m polyfactor "x^8 - 1"
python -m polyfactor "x^4 - 10x^2 + 1" --verbose     # prime, lift exponent, subsets tried
python -m polyfactor "x^16 + x" --mod 2              # all irreducibles of degree 1, 2, 4
python -m polyfactor "x^5 + 3x + 1" --mod 101 --method berlekamp
python -m polyfactor --count 10 --mod 2               # 99 irreducible binary polynomials of degree 10
```

As a library, polynomials are plain lists of integers, lowest degree first:

```python
from polyfactor import factor, gf_factor, is_irreducible

factor([-1, 0, 0, 0, 0, 0, 1])          # x^6 - 1
# (1, [([-1, 1], 1), ([1, 1], 1), ([1, -1, 1], 1), ([1, 1, 1], 1)])

gf_factor([1, 0, 0, 0, 1], 7)           # x^4 + 1 over GF(7)
# (1, [([1, 3, 1], 1), ([1, 4, 1], 1)])

is_irreducible([1, 0, -10, 0, 1])       # x^4 - 10x^2 + 1
# True
```

## Testing

```bash
python -m unittest discover -s tests -t . -v
```

41 tests, about 4 seconds. The point of the suite is that nothing is
checked against itself:

* **Brute force irreducibility.** Rabin's test is compared with trial
  division by every monic polynomial of lower degree, exhaustively for all
  polynomials up to degree 8 over GF(2) and smaller ranges for p = 3, 5, 7.
* **Gauss's formula.** The number of irreducibles found by enumeration must
  match the Mobius formula, and the binary counts must match OEIS A001037.
* **Two algorithms, one answer.** Cantor Zassenhaus and Berlekamp must agree
  factor for factor on random inputs, including a large prime (1 000 003)
  where Berlekamp switches to its randomised splitting.
* **The field identity.** `x^(p^n) - x` must factor into exactly one copy
  of every monic irreducible whose degree divides n.
* **Kronecker's method.** A completely independent, exhaustive
  interpolation search decides irreducibility of small integer polynomials;
  150 random polynomials are checked against it.
* **Cyclotomic polynomials.** `x^n - 1` for n = 1..40 must split into exactly
  the cyclotomic polynomials Phi_d, d | n, which the test builds by plain
  exact division.
* **Unique factorisation.** Products of known irreducibles with random
  multiplicities must factor back into exactly that multiset.
* **Adversarial inputs.** Swinnerton Dyer polynomials (irreducible over Z
  but splitting into linear and quadratic pieces mod every prime) and
  `x^4 + 1` (reducible mod every prime) exercise the recombination worst
  case; a product involving 2^61 - 1 checks big coefficients.
* **Hensel invariants.** Lifted factors stay monic, reduce to the modular
  factors and multiply back to `f` modulo p^l for several l.
* **SymPy, optionally.** If SymPy is installed, 60 random products are
  cross-checked against `sympy.factor_list`. The suite skips this test
  otherwise; during development an additional 300 integer and 600 modular
  random cases were compared with SymPy with zero mismatches.

## Design notes

* **Plain lists, not a Poly class.** Everything is `list[int]`, lowest
  degree first, normalised with no trailing zeros. Equality is `==`,
  printing is free, and every function is easy to test in isolation.
* **Linear Hensel lifting.** Quadratic lifting needs fewer steps, but the
  linear version is short, obviously correct and the lift exponents in
  practice are small (for `x^60 - 1`, 20 modular factors lift to 17^16 in a
  few milliseconds). The divide and conquer tree keeps multifactor lifting
  to O(r log r) two factor lifts.
* **Exponential recombination is kept on purpose.** Zassenhaus subset
  search is exponential in the number of modular factors; van Hoeij's
  lattice approach fixes that but would pull in LLL. Choosing the prime
  with the fewest factors and filtering with the trailing coefficient test
  makes the classic algorithm fast for everything realistic, including
  the degree 16 Swinnerton Dyer polynomial (8 modular factors, 16 trial
  divisions, about 6 ms).
* **The p th root trap.** In characteristic p a polynomial can have zero
  derivative without being constant (`x^p + 1`). The square free routine
  handles this by taking a p th root and recursing, which the tests hit
  with high multiplicity inputs over GF(2), GF(3) and GF(5).
* **A bug the tests caught.** The first version of randomised Berlekamp
  drew a fresh random scalar for every coefficient of a basis vector rather
  than one scalar per vector, producing elements outside the Berlekamp
  subalgebra that never split anything. The large prime cross-check
  against Cantor Zassenhaus caught it as a hang, which is exactly why two
  independent splitting algorithms are worth having.

## References

* J. von zur Gathen and J. Gerhard, *Modern Computer Algebra*, chapters 14 and 15.
* E. R. Berlekamp, Factoring polynomials over finite fields, 1967.
* D. G. Cantor and H. Zassenhaus, A new algorithm for factoring polynomials over finite fields, 1981.
* H. Zassenhaus, On Hensel factorization I, 1969.
* M. O. Rabin, Probabilistic algorithms in finite fields, 1980.
* D. Y. Y. Yun, On square free decomposition algorithms, 1976.

## License

MIT

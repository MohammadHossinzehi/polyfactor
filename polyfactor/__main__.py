"""Command line interface.

    python -m polyfactor "x^8 - 1"
    python -m polyfactor "x^4 + 1" --mod 7 --method berlekamp
    python -m polyfactor "x^4 - 10x^2 + 1" --verbose
    python -m polyfactor --count 6 --mod 2
"""

from __future__ import annotations

import argparse
import sys
import time

from .gffactor import count_irreducible, gf_factor
from .parse import format_factorization, parse_poly
from .zfactor import factor


def _is_prime(n: int) -> bool:
    return n >= 2 and all(n % d for d in range(2, int(n ** 0.5) + 1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        prog="polyfactor",
        description="Factor univariate polynomials over Z or GF(p).")
    ap.add_argument("poly", nargs="?", help='e.g. "x^6 - 1" or "3x^4 + 2x - 5"')
    ap.add_argument("--mod", type=int, metavar="P",
                    help="factor over GF(P) instead of Z (P must be prime)")
    ap.add_argument("--method", choices=["cz", "berlekamp"], default="cz",
                    help="splitting algorithm over GF(p) (default: cz)")
    ap.add_argument("--count", type=int, metavar="N",
                    help="print the number of monic irreducibles of degree N over GF(P)")
    ap.add_argument("--verbose", "-v", action="store_true",
                    help="show the prime, lift exponent and recombination work")
    args = ap.parse_args(argv)

    if args.mod is not None and not _is_prime(args.mod):
        ap.error(f"--mod must be prime, got {args.mod}")

    if args.count is not None:
        if args.mod is None:
            ap.error("--count needs --mod")
        print(count_irreducible(args.count, args.mod))
        return 0

    if args.poly is None:
        ap.error("a polynomial is required")
    try:
        f, var = parse_poly(args.poly)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if not f:
        print("error: cannot factor the zero polynomial", file=sys.stderr)
        return 2

    t0 = time.perf_counter()
    if args.mod is not None:
        lc, fs = gf_factor(f, args.mod, method=args.method)
        print(format_factorization(lc, fs, var) + f"   (mod {args.mod})")
    else:
        trace = {} if args.verbose else None
        unit, fs = factor(f, trace)
        print(format_factorization(unit, fs, var))
        if trace:
            print(f"  primes used      : {trace.get('primes')}", file=sys.stderr)
            print(f"  modular factors  : {trace.get('modular_factors')}", file=sys.stderr)
            print(f"  lift exponents   : {trace.get('lift_exponent', [])}", file=sys.stderr)
            print(f"  subsets tested   : {trace.get('subsets_tested', 0)}", file=sys.stderr)
    if args.verbose:
        print(f"  time             : {1000 * (time.perf_counter() - t0):.1f} ms", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

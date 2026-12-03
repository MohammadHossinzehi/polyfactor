"""polyfactor: exact univariate polynomial factorisation in pure Python.

Over GF(p):  square-free decomposition, distinct-degree factorisation,
Cantor-Zassenhaus and Berlekamp, Rabin's irreducibility test.

Over Z:      Yun square-free decomposition, multifactor Hensel lifting and
Zassenhaus recombination with the trailing-coefficient filter.
"""

from .gffactor import (
    berlekamp_subalgebra, count_irreducible, gf_berlekamp, gf_cantor_zassenhaus,
    gf_ddf, gf_edf, gf_factor, gf_is_irreducible, gf_sqf_list,
)
from .parse import format_factorization, format_poly, parse_poly
from .zfactor import factor, hensel_lift, is_irreducible, zassenhaus

__all__ = [
    "factor", "is_irreducible", "zassenhaus", "hensel_lift",
    "gf_factor", "gf_is_irreducible", "gf_sqf_list", "gf_ddf", "gf_edf",
    "gf_cantor_zassenhaus", "gf_berlekamp", "berlekamp_subalgebra",
    "count_irreducible", "parse_poly", "format_poly", "format_factorization",
]

__version__ = "1.0.0"

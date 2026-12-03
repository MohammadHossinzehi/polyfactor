"""Tiny parser and pretty-printer for expanded univariate polynomials.

Accepted input: sums of terms ``[coeff][*]x[^k]`` in a single variable,
e.g. ``"3x^4 - 2*x^2 + x - 7"``, ``"x**5 + 1"`` or ``"-y^3 + 2y"``.
Products and parentheses are intentionally not supported; this is an input
format for a factoriser, not a computer algebra system.
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple

from .gfpoly import Poly, trim

_TERM = re.compile(r"^(\d+)?\*?(?:([a-zA-Z])(?:\^(\d+))?)?$")


def parse_poly(text: str) -> Tuple[Poly, str]:
    """Return ``(coefficients, variable_name)``.

    Raises ``ValueError`` with a pointer to the offending term on bad input.
    """
    s = text.replace(" ", "").replace("**", "^")
    if not s:
        raise ValueError("empty polynomial")
    if s[0] not in "+-":
        s = "+" + s
    terms = re.findall(r"[+-][^+-]*", s)
    if "".join(terms) != s:
        raise ValueError(f"could not parse {text!r}")
    var: Optional[str] = None
    coeffs = {}
    for t in terms:
        sign, body = (-1 if t[0] == "-" else 1), t[1:]
        if not body:
            raise ValueError(f"dangling sign in {text!r}")
        m = _TERM.match(body)
        if not m or not body:
            raise ValueError(f"bad term {body!r} in {text!r}")
        num, v, exp = m.groups()
        if v is None and num is None:
            raise ValueError(f"bad term {body!r} in {text!r}")
        if v is not None:
            if var is None:
                var = v
            elif v != var:
                raise ValueError(f"mixed variables {var!r} and {v!r}")
        c = int(num) if num is not None else 1
        k = (int(exp) if exp is not None else 1) if v is not None else 0
        coeffs[k] = coeffs.get(k, 0) + sign * c
    n = max(coeffs) + 1
    return trim([coeffs.get(i, 0) for i in range(n)]), var or "x"


def format_poly(a: Poly, var: str = "x") -> str:
    """Human-friendly rendering, highest degree first."""
    if not a:
        return "0"
    parts: List[str] = []
    for k in range(len(a) - 1, -1, -1):
        c = a[k]
        if c == 0:
            continue
        sign = "-" if c < 0 else "+"
        mag = abs(c)
        if k == 0:
            body = str(mag)
        else:
            mono = var if k == 1 else f"{var}^{k}"
            body = mono if mag == 1 else f"{mag}*{mono}"
        parts.append((sign, body))
    first_sign, first_body = parts[0]
    out = ("-" if first_sign == "-" else "") + first_body
    for sign, body in parts[1:]:
        out += f" {sign} {body}"
    return out


def format_factorization(unit: int, factors, var: str = "x") -> str:
    """Render ``unit * prod g^m`` the way a human would write it."""
    pieces = []
    for g, m in factors:
        s = format_poly(g, var)
        if len(g) > 2 or (len(g) == 2 and g[0] != 0):
            s = f"({s})"
        pieces.append(s if m == 1 else f"{s}^{m}")
    if not pieces:
        return str(unit)
    body = " * ".join(pieces)
    if unit == 1:
        return body
    if unit == -1:
        return "-" + body
    return f"{unit} * {body}"

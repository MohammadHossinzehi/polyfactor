import io
import unittest
from contextlib import redirect_stderr, redirect_stdout

from polyfactor.__main__ import main
from polyfactor.parse import format_factorization, format_poly, parse_poly


class ParseTests(unittest.TestCase):
    def test_parse_variants(self):
        self.assertEqual(parse_poly("3x^4 - 2*x^2 + x - 7"), ([-7, 1, -2, 0, 3], "x"))
        self.assertEqual(parse_poly("x**5+1"), ([1, 0, 0, 0, 0, 1], "x"))
        self.assertEqual(parse_poly("-y^3 + 2y"), ([0, 2, 0, -1], "y"))
        self.assertEqual(parse_poly("x^2 + x^2 - 2x^2 + 5"), ([5], "x"))
        self.assertEqual(parse_poly("12"), ([12], "x"))

    def test_parse_errors(self):
        for bad in ["", "x^", "3x + 2y", "x + * 2", "x^2 +", "(x+1)"]:
            with self.subTest(bad), self.assertRaises(ValueError):
                parse_poly(bad)

    def test_round_trip(self):
        for s in ["x^3 - 2*x + 1", "-x^4 + 3", "7*x^2", "x - 1", "0"]:
            f, var = parse_poly(s) if s != "0" else ([], "x")
            self.assertEqual(format_poly(f, var), s)

    def test_format_factorization(self):
        self.assertEqual(format_factorization(1, [([0, 1], 2), ([-1, 1], 1)]), "x^2 * (x - 1)")
        self.assertEqual(format_factorization(-3, [([1, 0, 1], 1)]), "-3 * (x^2 + 1)")
        self.assertEqual(format_factorization(5, []), "5")


class CliTests(unittest.TestCase):
    def run_cli(self, *argv):
        out, err = io.StringIO(), io.StringIO()
        with redirect_stdout(out), redirect_stderr(err):
            code = main(list(argv))
        return code, out.getvalue().strip(), err.getvalue()

    def test_integer_factorisation(self):
        code, out, _ = self.run_cli("x^4 - 1")
        self.assertEqual(code, 0)
        self.assertEqual(out, "(x - 1) * (x + 1) * (x^2 + 1)")

    def test_modular_factorisation(self):
        for method in ("cz", "berlekamp"):
            code, out, _ = self.run_cli("x^4 + 1", "--mod", "7", "--method", method)
            self.assertEqual(out, "(x^2 + 3*x + 1) * (x^2 + 4*x + 1)   (mod 7)")

    def test_count(self):
        self.assertEqual(self.run_cli("--count", "10", "--mod", "2")[1], "99")

    def test_verbose_trace(self):
        code, out, err = self.run_cli("x^4 - 10x^2 + 1", "-v")
        self.assertEqual(out, "(x^4 - 10*x^2 + 1)")
        self.assertIn("lift exponents", err)

    def test_bad_input(self):
        code, _, err = self.run_cli("x^2 + + 1")
        self.assertEqual(code, 2)
        self.assertIn("error", err)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main(["x", "--mod", "8"])


if __name__ == "__main__":
    unittest.main()

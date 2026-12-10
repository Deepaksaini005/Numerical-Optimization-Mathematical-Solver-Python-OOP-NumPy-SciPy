import unittest

import numpy as np

from numerical_solver import LinearSystemSolver, OptimizationSolver, RootFindingSolver
from numerical_solver.expressions import SafeExpression
from numerical_solver.solvers import parse_matrix, parse_vector


class SafeExpressionTests(unittest.TestCase):
    def test_evaluates_math_expression_and_constants(self):
        expression = SafeExpression("sin(x) + pi", ["x"])
        self.assertAlmostEqual(expression({"x": 0}), np.pi)

    def test_rejects_python_execution(self):
        with self.assertRaises(ValueError):
            SafeExpression("__import__('os').system('echo unsafe')", ["x"])({"x": 1})


class OptimizationSolverTests(unittest.TestCase):
    def test_minimizes_quadratic(self):
        result = OptimizationSolver().solve("x**2 + y**2", ["x", "y"], [2, -1])
        self.assertTrue(result.success)
        np.testing.assert_allclose(result.point, [0, 0], atol=1e-5)
        self.assertAlmostEqual(result.value, 0, places=8)


class RootFindingSolverTests(unittest.TestCase):
    def test_brentq_finds_root(self):
        result = RootFindingSolver().solve("x**2 - 2", "brentq", bracket=(0, 2))
        self.assertTrue(result.converged)
        self.assertAlmostEqual(result.root, np.sqrt(2), places=8)

    def test_other_methods_find_root(self):
        cases = (
            ("bisect", {"bracket": (0, 2)}),
            ("secant", {"x0": 1, "x1": 2}),
            ("newton", {"x0": 1.5}),
        )
        for method, arguments in cases:
            with self.subTest(method=method):
                result = RootFindingSolver().solve("x**2 - 2", method, **arguments)
                self.assertTrue(result.converged)
                self.assertAlmostEqual(result.root, np.sqrt(2), places=8)

    def test_secant_requires_distinct_starting_values(self):
        with self.assertRaisesRegex(ValueError, "two distinct"):
            RootFindingSolver().solve("x**2 - 2", "secant", x0=1, x1=1)


class LinearSystemSolverTests(unittest.TestCase):
    def test_solves_system_and_reports_small_residual(self):
        matrix = parse_matrix("2,1\n1,3")
        vector = parse_vector("1,2")
        result = LinearSystemSolver().solve(matrix, vector)
        np.testing.assert_allclose(matrix @ result.solution, vector)
        self.assertLess(result.residual_norm, 1e-12)

    def test_rejects_singular_matrix(self):
        with self.assertRaisesRegex(ValueError, "singular"):
            LinearSystemSolver().solve(np.array([[1, 2], [2, 4]]), np.array([1, 2]))


if __name__ == "__main__":
    unittest.main()

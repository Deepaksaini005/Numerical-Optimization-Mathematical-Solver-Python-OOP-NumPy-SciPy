"""Object-oriented wrappers for numerical solvers."""

from __future__ import annotations

import csv
import io
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize, root_scalar

from .expressions import SafeExpression, validate_variables


@dataclass(frozen=True)
class OptimizationResult:
    point: np.ndarray
    value: float
    success: bool
    message: str
    iterations: int
    method: str


@dataclass(frozen=True)
class RootResult:
    root: float
    converged: bool
    iterations: int
    function_calls: int
    flag: str
    method: str


@dataclass(frozen=True)
class LinearSystemResult:
    solution: np.ndarray
    residual_norm: float
    condition_number: float


class OptimizationSolver:
    """Find a local minimum of a user-defined objective function."""

    METHODS = ("BFGS", "Nelder-Mead", "Powell")

    def solve(
        self,
        expression: str,
        variables: list[str],
        initial_guess: list[float],
        method: str = "BFGS",
    ) -> OptimizationResult:
        names = validate_variables(variables)
        if method not in self.METHODS:
            raise ValueError(f"Choose one of: {', '.join(self.METHODS)}.")
        if len(initial_guess) != len(names):
            raise ValueError("The number of initial values must match the variables.")
        if not np.all(np.isfinite(initial_guess)):
            raise ValueError("Initial values must be finite numbers.")

        objective = SafeExpression(expression, names)

        def evaluate(point: np.ndarray) -> float:
            value = objective(dict(zip(names, point)))
            result = np.asarray(value)
            if result.ndim != 0:
                raise ValueError("The objective expression must return a scalar.")
            return float(result)

        result = minimize(evaluate, np.asarray(initial_guess, dtype=float), method=method)
        return OptimizationResult(
            point=np.asarray(result.x, dtype=float),
            value=float(result.fun),
            success=bool(result.success),
            message=str(result.message),
            iterations=int(result.nit),
            method=method,
        )


class RootFindingSolver:
    """Find a root of a scalar function using SciPy's root_scalar methods."""

    METHODS = ("brentq", "bisect", "secant", "newton")

    def solve(
        self,
        expression: str,
        method: str,
        bracket: tuple[float, float] | None = None,
        x0: float | None = None,
        x1: float | None = None,
    ) -> RootResult:
        if method not in self.METHODS:
            raise ValueError(f"Choose one of: {', '.join(self.METHODS)}.")
        function = SafeExpression(expression, ["x"])

        def evaluate(x: float) -> float:
            value = np.asarray(function({"x": x}))
            if value.ndim != 0:
                raise ValueError("The function must return a scalar.")
            return float(value)

        if method in ("brentq", "bisect"):
            if bracket is None or len(bracket) != 2 or bracket[0] >= bracket[1]:
                raise ValueError("Enter a valid bracket with the lower bound below the upper bound.")
            result = root_scalar(evaluate, bracket=bracket, method=method)
        elif method == "secant":
            if x0 is None or x1 is None or x0 == x1:
                raise ValueError("The secant method requires two distinct starting values.")
            result = root_scalar(evaluate, x0=x0, x1=x1, method=method)
        else:
            if x0 is None:
                raise ValueError("Newton's method requires a starting value.")
            result = root_scalar(evaluate, x0=x0, method=method)

        return RootResult(
            root=float(result.root),
            converged=bool(result.converged),
            iterations=int(result.iterations),
            function_calls=int(result.function_calls),
            flag=str(result.flag),
            method=method,
        )


class LinearSystemSolver:
    """Solve a square linear system Ax = b."""

    def solve(self, matrix: np.ndarray, right_hand_side: np.ndarray) -> LinearSystemResult:
        coefficients = np.asarray(matrix, dtype=float)
        values = np.asarray(right_hand_side, dtype=float)
        if coefficients.ndim != 2 or coefficients.shape[0] != coefficients.shape[1]:
            raise ValueError("The coefficient matrix must be square.")
        if values.ndim != 1 or values.size != coefficients.shape[0]:
            raise ValueError("The right-hand side must have one value per matrix row.")
        if not np.all(np.isfinite(coefficients)) or not np.all(np.isfinite(values)):
            raise ValueError("Matrix and right-hand-side values must be finite.")
        try:
            solution = np.linalg.solve(coefficients, values)
        except np.linalg.LinAlgError as error:
            raise ValueError("The matrix is singular; this system has no unique solution.") from error
        return LinearSystemResult(
            solution=solution,
            residual_norm=float(np.linalg.norm(coefficients @ solution - values)),
            condition_number=float(np.linalg.cond(coefficients)),
        )


def parse_matrix(text: str) -> np.ndarray:
    """Parse a comma-separated matrix with one row per line."""
    rows = []
    try:
        for row in csv.reader(io.StringIO(text.strip())):
            if not row:
                continue
            rows.append([float(value.strip()) for value in row])
    except ValueError as error:
        raise ValueError("Enter the matrix as comma-separated numbers, one row per line.") from error
    if not rows or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("The matrix must contain non-empty rows of equal length.")
    return np.asarray(rows, dtype=float)


def parse_vector(text: str) -> np.ndarray:
    """Parse a comma- or whitespace-separated vector."""
    try:
        values = [float(value) for value in text.replace(",", " ").split()]
    except ValueError as error:
        raise ValueError("Enter the vector as comma- or whitespace-separated numbers.") from error
    if not values:
        raise ValueError("Enter at least one right-hand-side value.")
    return np.asarray(values, dtype=float)

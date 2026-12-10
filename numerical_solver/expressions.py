"""Safe evaluation of user-entered mathematical expressions."""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Mapping

import numpy as np


_BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_UNARY_OPERATORS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS = {
    "abs": np.abs,
    "acos": np.arccos,
    "asin": np.arcsin,
    "atan": np.arctan,
    "cos": np.cos,
    "exp": np.exp,
    "log": np.log,
    "sin": np.sin,
    "sqrt": np.sqrt,
    "tan": np.tan,
}
_CONSTANTS = {"e": math.e, "pi": math.pi}
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def validate_variables(variables: list[str]) -> tuple[str, ...]:
    """Validate and normalize variable names for an expression."""
    normalized = tuple(variable.strip() for variable in variables)
    if not normalized or any(not _IDENTIFIER.fullmatch(name) for name in normalized):
        raise ValueError("Provide one or more valid variable names, such as x or x,y.")
    if len(set(normalized)) != len(normalized):
        raise ValueError("Variable names must be unique.")
    reserved = set(_FUNCTIONS) | set(_CONSTANTS)
    if any(name in reserved for name in normalized):
        raise ValueError("Variable names cannot shadow supported functions or constants.")
    return normalized


class SafeExpression:
    """Evaluate a restricted arithmetic expression without executing Python code."""

    def __init__(self, expression: str, variables: list[str] | tuple[str, ...]) -> None:
        self.variables = validate_variables(list(variables))
        if not expression.strip():
            raise ValueError("Enter a mathematical expression.")
        if len(expression) > 500:
            raise ValueError("Expression is too long (maximum 500 characters).")
        try:
            self._tree = ast.parse(expression, mode="eval")
        except SyntaxError as error:
            raise ValueError("Expression syntax is invalid.") from error
        if sum(1 for _ in ast.walk(self._tree)) > 100:
            raise ValueError("Expression is too complex (maximum 100 syntax nodes).")
        self.expression = expression

    def __call__(self, values: Mapping[str, object]) -> object:
        missing = set(self.variables) - values.keys()
        if missing:
            raise ValueError(f"Missing values for: {', '.join(sorted(missing))}.")
        return self._evaluate(self._tree.body, values)

    def _evaluate(self, node: ast.AST, values: Mapping[str, object]) -> object:
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in values:
                return values[node.id]
            if node.id in _CONSTANTS:
                return _CONSTANTS[node.id]
            raise ValueError(f"Unsupported name '{node.id}'.")
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPERATORS:
            left = self._evaluate(node.left, values)
            right = self._evaluate(node.right, values)
            return _BINARY_OPERATORS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPERATORS:
            return _UNARY_OPERATORS[type(node.op)](self._evaluate(node.operand, values))
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCTIONS
            and not node.keywords
        ):
            arguments = [self._evaluate(argument, values) for argument in node.args]
            if len(arguments) != 1:
                raise ValueError(f"Function '{node.func.id}' requires one argument.")
            return _FUNCTIONS[node.func.id](arguments[0])
        raise ValueError("Expression contains an unsupported operation.")

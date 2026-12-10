"""Plot helpers for one-dimensional mathematical functions."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from .expressions import SafeExpression


def plot_function(
    expression: str,
    x_min: float,
    x_max: float,
    *,
    marker: float | None = None,
    title: str = "Function plot",
    show_zero_line: bool = True,
) -> plt.Figure:
    if not np.isfinite(x_min) or not np.isfinite(x_max) or x_min >= x_max:
        raise ValueError("Plot range must have a finite lower bound below its upper bound.")
    function = SafeExpression(expression, ["x"])
    x_values = np.linspace(x_min, x_max, 500)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        y_values = np.asarray(function({"x": x_values}), dtype=float)
    if y_values.shape != x_values.shape:
        raise ValueError("The function must return one value for each x.")
    y_values[~np.isfinite(y_values)] = np.nan
    if np.all(np.isnan(y_values)):
        raise ValueError("The function has no finite values in the selected plot range.")

    figure, axis = plt.subplots()
    axis.plot(x_values, y_values, label=f"f(x) = {expression}")
    if show_zero_line:
        axis.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    if marker is not None:
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            marker_value = float(function({"x": marker}))
        if np.isfinite(marker_value):
            axis.scatter([marker], [marker_value], color="crimson", zorder=3, label=f"x = {marker:.5g}")
    axis.set(title=title, xlabel="x", ylabel="f(x)")
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    return figure

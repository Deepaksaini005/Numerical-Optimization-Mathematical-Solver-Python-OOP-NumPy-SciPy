# Numerical Optimization & Mathematical Solver

An object-oriented Python application for mathematical and numerical
optimization. It provides reusable solver classes, numerical methods for
linear equations and scalar roots, and visualizations with Matplotlib through
a Streamlit interface.

## Features

- Unconstrained local minimization with BFGS, Nelder-Mead, and Powell.
- Scalar root finding with Brent's method, bisection, secant, and Newton's method.
- Square linear-system solving with residual and condition-number reporting.
- One-dimensional plots for root finding and optimization.
- Restricted mathematical expressions (not arbitrary Python execution). Supported
  operators are `+`, `-`, `*`, `/`, `**`, and `%`. Supported functions include
  `sin`, `cos`, `tan`, `asin`, `acos`, `atan`, `sqrt`, `log`, `exp`, and `abs`;
  constants `pi` and `e` are also available.

## Run locally

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Run tests

```powershell
python -m unittest discover -s tests -v
```

The linear-system matrix is entered as comma-separated rows, with the right-hand
side entered as comma- or whitespace-separated values.

"""Streamlit interface for the numerical solver MVP."""

import numpy as np
import streamlit as st

from numerical_solver import LinearSystemSolver, OptimizationSolver, RootFindingSolver
from numerical_solver.plotting import plot_function
from numerical_solver.solvers import parse_matrix, parse_vector


st.set_page_config(page_title="Numerical Solver", layout="wide")
st.title("Numerical Optimization & Mathematical Solver")
st.caption("Explore numerical methods with a small, object-oriented Python solver.")

solver_choice = st.sidebar.radio(
    "Choose a solver",
    ("Optimization", "Root finding", "Linear systems"),
)


def show_optimization() -> None:
    st.subheader("Unconstrained optimization")
    st.write("Find a local minimum of an objective function using SciPy.")
    with st.form("optimization_form"):
        objective = st.text_input("Objective f(x, y, ...)", "x**2 + y**2")
        variables_text = st.text_input("Variables (comma-separated)", "x,y")
        initial_text = st.text_input("Initial guess (comma-separated)", "2,-1")
        method = st.selectbox("Method", OptimizationSolver.METHODS)
        submitted = st.form_submit_button("Minimize")

    if submitted:
        try:
            variables = [item.strip() for item in variables_text.split(",")]
            initial_guess = [float(item.strip()) for item in initial_text.split(",")]
            result = OptimizationSolver().solve(objective, variables, initial_guess, method)
            st.metric("Objective value", f"{result.value:.8g}")
            st.write("Solution:", {name: float(value) for name, value in zip(variables, result.point)})
            st.write(
                f"Converged: **{result.success}** · Iterations: **{result.iterations}** · "
                f"Method: **{result.method}**"
            )
            st.caption(result.message)
            if len(variables) == 1:
                figure = plot_function(
                    objective,
                    -5,
                    5,
                    marker=float(result.point[0]),
                    title="Objective function",
                    show_zero_line=False,
                )
                st.pyplot(figure)
                import matplotlib.pyplot as plt

                plt.close(figure)
            else:
                st.info("Function plots are available for one-variable optimization.")
        except (ValueError, ArithmeticError, RuntimeError) as error:
            st.error(str(error))


def show_root_finding() -> None:
    st.subheader("Scalar root finding")
    st.write("Find x such that f(x) = 0.")
    with st.form("root_form"):
        expression = st.text_input("Function f(x)", "x**3 - x - 2")
        method = st.selectbox("Method", RootFindingSolver.METHODS)
        first = st.number_input("Lower bracket / first starting value", value=1.0)
        second = st.number_input("Upper bracket / second starting value", value=2.0)
        plot_min = st.number_input("Plot x minimum", value=-3.0)
        plot_max = st.number_input("Plot x maximum", value=3.0)
        submitted = st.form_submit_button("Find root")

    if submitted:
        try:
            bracket = (first, second)
            result = RootFindingSolver().solve(
                expression,
                method,
                bracket=bracket,
                x0=first,
                x1=second,
            )
            st.metric("Root", f"{result.root:.10g}")
            st.write(
                f"Converged: **{result.converged}** · Iterations: **{result.iterations}** · "
                f"Function calls: **{result.function_calls}**"
            )
            st.caption(result.flag)
            figure = plot_function(
                expression,
                plot_min,
                plot_max,
                marker=result.root,
                title="Root-finding function",
            )
            st.pyplot(figure)
            import matplotlib.pyplot as plt

            plt.close(figure)
        except (ValueError, ArithmeticError, RuntimeError) as error:
            st.error(str(error))


def show_linear_system() -> None:
    st.subheader("Linear system solver")
    st.write("Solve the square system Ax = b using NumPy.")
    with st.form("linear_form"):
        matrix_text = st.text_area("Matrix A (comma-separated rows)", "2,1\n1,3")
        vector_text = st.text_input("Right-hand side b", "1,2")
        submitted = st.form_submit_button("Solve system")

    if submitted:
        try:
            result = LinearSystemSolver().solve(parse_matrix(matrix_text), parse_vector(vector_text))
            st.write("Solution x:")
            st.code(np.array2string(result.solution, precision=8))
            st.write(f"Residual norm: **{result.residual_norm:.3g}**")
            st.write(f"Condition number: **{result.condition_number:.6g}**")
        except (ValueError, ArithmeticError) as error:
            st.error(str(error))


if solver_choice == "Optimization":
    show_optimization()
elif solver_choice == "Root finding":
    show_root_finding()
else:
    show_linear_system()

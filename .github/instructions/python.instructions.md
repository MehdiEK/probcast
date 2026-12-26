
---
applyTo: "src/**/*.py"
---

# Python Development Instructions

## 1. General Style

- Follow PEP 8 and the project's Ruff configuration.
- Prefer straightforward, idiomatic Python.
- Use descriptive names for functions, variables and classes.
- Keep functions short and focused.
- Avoid unnecessary nesting and complicated control flow.
- Prefer explicit behavior over implicit magic.
- Avoid unnecessary comments.

## 2. Type Hints

- Add type hints to all public functions.
- Use appropriate return types.
- Use modern Python typing syntax supported by Python >= 3.13.
- Follow the existing conventions for internal functions.
- Avoid `Any` unless there is a justified reason.

## 3. NumPy and Numerical Code

- Prefer vectorized NumPy operations over Python loops.
- Avoid unnecessary intermediate arrays and computations.
- Be explicit about numerical assumptions.
- Consider floating-point precision and potential overflow.
- Avoid silently changing input types or shapes.
- Follow the existing policy for array-like inputs.
- Follow the existing policy for dimensionality and broadcasting.

Do not introduce SciPy or other numerical dependencies unless explicitly approved.

## 4. Public API

- Keep public interfaces consistent with existing functions.
- Do not change existing function signatures without justification.
- Export new public functions through the appropriate __init__.py files.
- Update __all__ when the project uses it.
- Document input requirements, return values and exceptions.

## 5. Validation and Error Handling

- Reuse existing validation utilities.
- Do not duplicate validation logic.
- Do not weaken existing validation rules.
- Do not silently ignore invalid inputs.
- Preserve established exception types and error messages.

Before modifying a validation helper, inspect all its usages and tests.

## 6. Docstrings

Follow the existing project docstring convention exactly.

For public functions, include the relevant sections:
- Summary
- Formula or mathematical definition, when applicable
- Parameters
- Returns
- Raises
- Notes
- Examples

Use examples that are short, runnable and consistent with the actual API.

Do not invent a new docstring format.

Example of expected docstring format for a quantile_coverage function : 

"""
    Compute empirical coverage and Wilson intervals for forecast quantiles.

    :param y_true : array-like of shape (n,)
        Observed values.
    :param y_pred : array-like of shape (n, k)
        Predicted quantile values.
    :param quantiles : array-like of shape (k,)
        Strictly increasing quantile levels in (0, 1).
    :param strict : bool, default=False
        If True, count observations strictly below the predicted quantile.
        Otherwise, ties count as covered.
    :param nan_policy : {"raise", "omit"}, default="raise"
        Raise on NaN values, or omit every row containing a NaN.
    :param confidence : float, default=0.95
        Confidence level for the two-sided Wilson score intervals.

    :return QuantileCoverageResult:
        Quantile levels, empirical coverage, deviation from each target,
        Wilson interval bounds, and the number of observations used.

    :raises ValueError:
        If inputs have invalid shapes or quantile levels, the confidence or
        NaN policy is invalid, NaNs are present with ``nan_policy="raise"``,
        or no observations remain after omission.

    Examples
    --------
    >>> quantile_coverage([1, 2], [[1], [3]], [0.5]).empirical
    array([1.])
    """

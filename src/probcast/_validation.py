from numbers import Real

import numpy as np
from numpy.typing import ArrayLike, NDArray


def check_quantile_inputs(
    y_true: ArrayLike, y_pred: ArrayLike, quantiles: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """
    Check the inputs for quantile loss functions.

    :param y_true: ArrayLike
        1D-Array of observed values of length n
    :param y_pred: ArrayLike
        1D or 2D-Array of forecasted quantiles (n, k)
    :param quantiles: ArrayLike
        1D-array of targets quantiles between 0 and 1

    :return: Tuple of (y, q_pred, taus) as np.ndarray
    """
    y = np.asarray(y_true, dtype=float)
    q_pred = np.asarray(y_pred, dtype=float)
    taus = np.asarray(quantiles, dtype=float)

    if y.ndim != 1:
        raise ValueError("y_true must be 1-D")
    if taus.ndim != 1:
        raise ValueError("quantiles must be 1-D")
    if q_pred.shape != (y.shape[0], taus.shape[0]):
        raise ValueError(f"y_pred must have shape (n, k); got {q_pred.shape}")
    if not (np.all(taus > 0) and np.all(taus < 1) and np.all(np.diff(taus) > 0)):
        raise ValueError("quantiles must be strictly increasing and in (0, 1)")
    return y, q_pred, taus


def check_pit_inputs(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    quantiles: ArrayLike,
    *,
    sort_quantiles: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Validate finite, non-crossing quantile inputs for PIT calculations."""
    y, q_pred, taus = check_quantile_inputs(y_true, y_pred, quantiles)

    if not taus.size:
        raise ValueError("quantiles must contain at least one level")
    if not y.size:
        raise ValueError("y_true must contain at least one observation")
    if not isinstance(sort_quantiles, (bool, np.bool_)):
        raise TypeError(f"sort_quantiles must be a bool; got {sort_quantiles!r}")

    for name, array in (("y_true", y), ("y_pred", q_pred)):
        if not np.isfinite(array).all():
            raise ValueError(f"{name} must contain only finite values")

    if sort_quantiles:
        q_pred = np.sort(q_pred, axis=1)
    elif np.any(np.diff(q_pred, axis=1) < 0):
        raise ValueError(
            "y_pred quantiles must be non-decreasing in each row; "
            "pass sort_quantiles=True to sort each row"
        )

    return y, q_pred, taus


def check_crps_ensemble_inputs(
    y_true: ArrayLike, ens: ArrayLike, fair: bool
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate observations, ensemble members, and the estimator option."""
    y = _as_float_array("y_true", y_true)
    members = _as_float_array("ens", ens)

    if not isinstance(fair, (bool, np.bool_)):
        raise TypeError(f"fair must be a bool; got {fair!r}")
    if members.ndim == 0:
        raise ValueError("ens must have at least 1 dimension")
    if members.shape[-1] == 0:
        raise ValueError("ens must contain at least one ensemble member")
    if members.shape[:-1] != y.shape:
        raise ValueError(
            "ens leading dimensions must match y_true; "
            f"got {members.shape[:-1]} and {y.shape}"
        )
    if fair and members.shape[-1] == 1:
        raise ValueError("fair=True requires at least two ensemble members")

    for name, array in (("y_true", y), ("ens", members)):
        if np.isinf(array).any():
            raise ValueError(f"{name} must not contain infinite values")

    return y, members


def _as_float_array(name: str, values: ArrayLike) -> NDArray[np.float64]:
    try:
        return np.asarray(values, dtype=float)
    except (TypeError, ValueError, OverflowError):
        raise TypeError(
            f"{name} must be convertible to a float array; got {values!r}"
        ) from None


def check_interval_bounds(
    lower: ArrayLike, upper: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate and convert matching interval bounds."""
    lo = _as_float_array("lower", lower)
    hi = _as_float_array("upper", upper)

    if lo.shape != hi.shape:
        raise ValueError(
            f"lower and upper must have identical shapes; got {lo.shape} and {hi.shape}"
        )
    if lo.ndim == 0:
        raise ValueError("lower and upper must have at least 1 dimension")
    if lo.size == 0:
        raise ValueError("lower and upper must not be empty")

    for name, array in (("lower", lo), ("upper", hi)):
        non_finite = array[~np.isfinite(array)]
        if non_finite.size:
            raise ValueError(
                f"{name} must contain only finite values; found {non_finite}"
            )

    if np.any(lo > hi):
        invalid = np.argwhere(lo > hi)
        first_index = tuple(invalid[0])
        raise ValueError(
            "lower must be less than or equal to upper element-wise; "
            f"got lower={lo[first_index]} and upper={hi[first_index]} "
            f"at index {first_index}"
        )

    return lo, hi


def check_interval_inputs(
    y_true: ArrayLike, lower: ArrayLike, upper: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Validate observations and their matching interval bounds."""
    y = _as_float_array("y_true", y_true)
    lo, hi = check_interval_bounds(lower, upper)

    if not (y.shape == lo.shape == hi.shape):
        raise ValueError(
            "y_true, lower, and upper must have identical shapes; "
            f"got {y.shape}, {lo.shape}, and {hi.shape}"
        )

    non_finite = y[~np.isfinite(y)]
    if non_finite.size:
        raise ValueError(f"y_true must contain only finite values; found {non_finite}")

    return y, lo, hi


def check_interval_inputs_with_alpha(
    y_true: ArrayLike, lower: ArrayLike, upper: ArrayLike, alpha: float
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], float]:
    """Validate observations, interval bounds, and nominal miscoverage."""
    y, lo, hi = check_interval_inputs(y_true, lower, upper)

    if isinstance(alpha, bool) or not isinstance(alpha, Real):
        raise TypeError(f"alpha must be a real scalar; got {alpha!r}")
    alpha_value = float(alpha)
    if not np.isfinite(alpha_value) or not 0.0 < alpha_value < 1.0:
        raise ValueError(f"alpha must be finite and in (0, 1); got {alpha_value}")

    return y, lo, hi, alpha_value

from numbers import Integral, Real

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


def _check_marginal_calibration_thresholds(
    thresholds: ArrayLike | None, y_true: NDArray[np.float64]
) -> NDArray[np.float64]:
    if thresholds is None:
        return np.unique(y_true)

    values = _as_float_array("thresholds", thresholds)
    if values.ndim != 1:
        raise ValueError("thresholds must be 1-D")
    if values.size == 0:
        raise ValueError("thresholds must not be empty")
    if not np.isfinite(values).all():
        raise ValueError("thresholds must contain only finite values")
    return values


def check_marginal_calibration_sample_inputs(
    y_true: ArrayLike,
    samples: ArrayLike,
    thresholds: ArrayLike | None,
    nan_policy: str,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Validate observations, ensemble samples, thresholds, and NaN policy."""
    y, members = check_crps_ensemble_inputs(y_true, samples, fair=False)
    if y.ndim != 1:
        raise ValueError("y_true must be 1-D")
    if nan_policy not in ("raise", "omit"):
        raise ValueError("nan_policy must be either 'raise' or 'omit'")

    rows_with_nan = np.isnan(y) | np.isnan(members).any(axis=1)
    if nan_policy == "raise" and rows_with_nan.any():
        raise ValueError("y_true and samples must not contain NaN values")
    if nan_policy == "omit":
        y = y[~rows_with_nan]
        members = members[~rows_with_nan]
    if y.size == 0:
        raise ValueError("no observations remain after applying nan_policy")

    return y, members, _check_marginal_calibration_thresholds(thresholds, y)


def check_marginal_calibration_quantile_inputs(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    quantile_levels: ArrayLike,
    thresholds: ArrayLike | None,
    nan_policy: str,
    sort_quantiles: bool,
) -> tuple[
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
    NDArray[np.float64],
]:
    """Validate marginal calibration quantiles, thresholds, and NaN policy."""
    y, predictions, levels = check_quantile_inputs(y_true, y_pred, quantile_levels)
    if nan_policy not in ("raise", "omit"):
        raise ValueError("nan_policy must be either 'raise' or 'omit'")

    rows_with_nan = np.isnan(y) | np.isnan(predictions).any(axis=1)
    if nan_policy == "raise" and rows_with_nan.any():
        raise ValueError("y_true and y_pred must not contain NaN values")
    if nan_policy == "omit":
        y = y[~rows_with_nan]
        predictions = predictions[~rows_with_nan]
    if y.size == 0:
        raise ValueError("no observations remain after applying nan_policy")

    y, predictions, levels = check_pit_inputs(
        y, predictions, levels, sort_quantiles=sort_quantiles
    )
    threshold_values = _check_marginal_calibration_thresholds(thresholds, y)
    return y, predictions, levels, threshold_values


def check_sharpness_sample_inputs(
    samples: ArrayLike, levels: ArrayLike, nan_policy: str
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Validate forecast samples, central interval levels, and NaN policy."""
    forecasts = _check_sharpness_forecast_matrix("samples", samples, nan_policy)
    central_levels = _check_sharpness_levels(levels, name="levels")
    return forecasts, central_levels


def check_sharpness_quantile_inputs(
    quantile_values: ArrayLike,
    quantile_levels: ArrayLike,
    levels: ArrayLike,
    nan_policy: str,
    sort_quantiles: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Validate quantile forecast arrays, levels, and row ordering."""
    predictions = _check_sharpness_forecast_matrix(
        "quantile_values", quantile_values, nan_policy
    )
    supplied_levels = _check_sharpness_levels(quantile_levels, name="quantile_levels")
    central_levels = _check_sharpness_levels(levels, name="levels")

    if predictions.shape[1] != supplied_levels.size:
        raise ValueError(
            "quantile_values must have one column per quantile level; "
            f"got {predictions.shape[1]} columns and {supplied_levels.size} levels"
        )
    if not isinstance(sort_quantiles, (bool, np.bool_)):
        raise TypeError(f"sort_quantiles must be a bool; got {sort_quantiles!r}")

    if not sort_quantiles and np.any(np.diff(predictions, axis=1) < 0.0):
        raise ValueError(
            "quantile_values must be non-decreasing in each row; "
            "pass sort_quantiles=True to sort each row"
        )

    return predictions, supplied_levels, central_levels


def _check_sharpness_levels(levels: ArrayLike, *, name: str) -> NDArray[np.float64]:
    values = _as_float_array(name, levels)
    if values.ndim != 1:
        raise ValueError(f"{name} must be 1-D")
    if values.size == 0:
        raise ValueError(f"{name} must contain at least one level")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must contain only finite values")
    if not (
        np.all(values > 0.0) and np.all(values < 1.0) and np.all(np.diff(values) > 0.0)
    ):
        raise ValueError(f"{name} must be strictly increasing and in (0, 1)")
    return values


def _check_sharpness_forecast_matrix(
    name: str, values: ArrayLike, nan_policy: str
) -> NDArray[np.float64]:
    forecasts = _as_float_array(name, values)
    if forecasts.ndim != 2:
        raise ValueError(f"{name} must be 2-D")
    if forecasts.shape[0] == 0:
        raise ValueError(f"{name} must contain at least one time")
    if forecasts.shape[1] == 0:
        raise ValueError(f"{name} must contain at least one forecast value per time")
    if nan_policy not in ("raise", "omit"):
        raise ValueError("nan_policy must be either 'raise' or 'omit'")
    if np.isinf(forecasts).any():
        raise ValueError(f"{name} must not contain infinite values")

    rows_with_nan = np.isnan(forecasts).any(axis=1)
    if nan_policy == "raise" and rows_with_nan.any():
        raise ValueError(f"{name} must not contain NaN values")
    if nan_policy == "omit":
        forecasts = forecasts[~rows_with_nan]
    if forecasts.shape[0] == 0:
        raise ValueError("no observations remain after applying nan_policy")
    return forecasts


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


def check_dm_test_inputs(
    scores_a: ArrayLike,
    scores_b: ArrayLike,
    h: int,
    lags: int | None,
    alternative: str,
    hln: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64], int, int | None, str, bool]:
    """Validate and convert inputs for a Diebold-Mariano test."""
    a = _as_float_array("scores_a", scores_a)
    b = _as_float_array("scores_b", scores_b)

    if a.ndim != 1:
        raise ValueError("scores_a must be 1-D")
    if b.ndim != 1:
        raise ValueError("scores_b must be 1-D")
    if a.shape != b.shape:
        raise ValueError(
            "scores_a and scores_b must have the same length; "
            f"got {a.shape[0]} and {b.shape[0]}"
        )
    if not np.isfinite(a).all():
        raise ValueError("scores_a must contain only finite values")
    if not np.isfinite(b).all():
        raise ValueError("scores_b must contain only finite values")
    if a.size < 3:
        raise ValueError("scores_a and scores_b must contain at least 3 observations")

    if isinstance(h, (bool, np.bool_)) or not isinstance(h, Integral) or h < 1:
        raise ValueError(f"h must be an integer >= 1; got {h!r}")
    if lags is not None and (
        isinstance(lags, (bool, np.bool_)) or not isinstance(lags, Integral) or lags < 0
    ):
        raise ValueError(f"lags must be None or an integer >= 0; got {lags!r}")
    if lags is not None and lags >= a.size:
        raise ValueError(
            f"lags must be less than the number of observations ({a.size})"
        )
    if not isinstance(alternative, str) or alternative not in (
        "two-sided",
        "less",
        "greater",
    ):
        raise ValueError(
            "alternative must be 'two-sided', 'less', or 'greater'; "
            f"got {alternative!r}"
        )
    if not isinstance(hln, (bool, np.bool_)):
        raise ValueError(f"hln must be a bool; got {hln!r}")

    h_value = int(h)
    lags_value = None if lags is None else int(lags)
    hln_value = bool(hln)

    if hln_value:
        n = a.size
        factor_argument = n + 1 - 2 * h_value + h_value * (h_value - 1) / n
        if factor_argument <= 0:
            raise ValueError(
                f"the HLN correction factor must be positive; got {factor_argument}"
            )

    return a, b, h_value, lags_value, alternative, hln_value

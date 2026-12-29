from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from probcast._validation import (
    check_marginal_calibration_quantile_inputs,
    check_marginal_calibration_sample_inputs,
)


@dataclass(frozen=True)
class MarginalCalibrationResult:
    """Marginal calibration curves evaluated at their thresholds."""

    thresholds: NDArray[np.float64]
    forecast_cdf: NDArray[np.float64]
    observed_cdf: NDArray[np.float64]
    difference: NDArray[np.float64]
    extrapolated_fraction: NDArray[np.float64]


def marginal_calibration_from_samples(
    y_true: ArrayLike,
    samples: ArrayLike,
    *,
    thresholds: ArrayLike | None = None,
    nan_policy: str = "raise",
) -> MarginalCalibrationResult:
    """Compute marginal calibration from forecast samples.

    Each forecast CDF is the empirical CDF of its ensemble members, using
    ``member <= threshold``. Rows containing NaNs can be omitted as a whole.

    :param y_true: array-like of shape (n,)
        Observed values.
    :param samples: array-like of shape (n, m)
        Forecast ensemble members, with at least one member per observation.
    :param thresholds: array-like of shape (k,), optional
        Thresholds at which to evaluate the curves. By default, use the sorted
        unique observations. Explicit threshold order is preserved.
    :param nan_policy: {"raise", "omit"}, default="raise"
        Raise on NaN values or omit every row containing a NaN.

    :return MarginalCalibrationResult:
        Thresholds, forecast and observed CDFs, their difference, and a
        zero-valued extrapolated fraction.

    :raises TypeError: If an input cannot be converted to a float array.
    :raises ValueError: If shapes are invalid, values are non-finite, the NaN
        policy is unsupported, or no observations remain after omission.

    Examples
    --------
    >>> result = marginal_calibration_from_samples([0, 1], [[0, 2], [0, 2]])
    >>> result.difference
    array([ 0. , -0.5])
    """
    y, members, threshold_values = check_marginal_calibration_sample_inputs(
        y_true, samples, thresholds, nan_policy
    )

    # Pooling is equivalent to averaging per-row empirical CDFs because every
    # observation has the same number of ensemble members.
    forecast_cdf = (
        np.searchsorted(np.sort(members, axis=None), threshold_values, side="right")
        / members.size
    )
    observed_cdf = np.searchsorted(np.sort(y), threshold_values, side="right") / y.size

    return MarginalCalibrationResult(
        thresholds=threshold_values,
        forecast_cdf=forecast_cdf,
        observed_cdf=observed_cdf,
        difference=forecast_cdf - observed_cdf,
        extrapolated_fraction=np.zeros(threshold_values.size, dtype=float),
    )


def marginal_calibration_from_quantiles(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    quantile_levels: ArrayLike,
    *,
    thresholds: ArrayLike | None = None,
    nan_policy: str = "raise",
    sort_quantiles: bool = False,
) -> MarginalCalibrationResult:
    """Compute marginal calibration from forecast quantiles.

    The forecast CDF is linearly interpolated between each row's quantile
    values and levels. Outside the supplied quantile range, the CDF is
    approximated by ``tau_min / 2`` below and ``(1 + tau_max) / 2`` above.
    Repeated forecast values use the highest associated quantile level.

    At each threshold, ``extrapolated_fraction`` is the fraction of valid
    forecast rows whose quantile range does not include that threshold:
    ``threshold < y_pred[t, 0]`` or ``threshold > y_pred[t, -1]``. A threshold
    equal to a quantile endpoint is not extrapolated. This fraction indicates
    how many forecast CDF values use the tail approximation; it is not a
    probability or an uncertainty measure.

    :param y_true: array-like of shape (n,)
        Observed values.
    :param y_pred: array-like of shape (n, q)
        Forecast values for each quantile level, non-decreasing within each
        row unless ``sort_quantiles=True``.
    :param quantile_levels: array-like of shape (q,)
        Strictly increasing quantile levels in (0, 1).
    :param thresholds: array-like of shape (k,), optional
        Thresholds at which to evaluate the curves. By default, use the sorted
        unique observations. Explicit threshold order is preserved.
    :param nan_policy: {"raise", "omit"}, default="raise"
        Raise on NaN values or omit every row containing a NaN.
    :param sort_quantiles: bool, default=False
        Sort each row of forecast values instead of rejecting crossings.

    :return MarginalCalibrationResult:
        Thresholds, forecast and observed CDFs, their difference, and the
        fraction of valid forecast rows extrapolated at each threshold.

    :raises TypeError: If an input cannot be converted to a float array or
        ``sort_quantiles`` is not a bool.
    :raises ValueError: If shapes, quantile levels, or the NaN policy are
        invalid; forecasts cross; non-finite values are present; or no
        observations remain after omission.

    Examples
    --------
    >>> result = marginal_calibration_from_quantiles(
    ...     [0, 1], [[-1, 1], [0, 2]], [0.25, 0.75]
    ... )
    >>> result.forecast_cdf
    array([0.375, 0.625])
    """
    y, predictions, levels, threshold_values = (
        check_marginal_calibration_quantile_inputs(
            y_true,
            y_pred,
            quantile_levels,
            thresholds,
            nan_policy,
            sort_quantiles,
        )
    )

    n_rows, n_levels = predictions.shape
    threshold_grid = np.broadcast_to(threshold_values, (n_rows, threshold_values.size))

    # Give every repeated forecast value its highest quantile level. This
    # ensures interpolation into a tied value reaches the top of that tie.
    is_last_at_value = np.ones(predictions.shape, dtype=bool)
    is_last_at_value[:, :-1] = predictions[:, :-1] < predictions[:, 1:]
    level_indices = np.broadcast_to(np.arange(n_levels), predictions.shape)
    last_indices = np.minimum.accumulate(
        np.where(is_last_at_value, level_indices, n_levels)[:, ::-1], axis=1
    )[:, ::-1]
    row_levels = levels[last_indices]

    # Count the knots at or below each threshold. The comparison temporarily
    # has shape (rows, thresholds, quantiles); neighboring knots define each
    # row's linear interpolation interval.
    insertion = np.sum(threshold_grid[:, :, None] >= predictions[:, None, :], axis=2)
    left_indices = np.clip(insertion - 1, 0, n_levels - 1)
    right_indices = np.clip(insertion, 0, n_levels - 1)
    left_values = np.take_along_axis(predictions, left_indices, axis=1)
    right_values = np.take_along_axis(predictions, right_indices, axis=1)
    left_levels = np.take_along_axis(row_levels, left_indices, axis=1)
    right_levels = np.take_along_axis(row_levels, right_indices, axis=1)

    # Equal neighboring knots occur for exact hits and out-of-range thresholds;
    # use a harmless denominator there, then replace tail values below.
    widths = right_values - left_values
    safe_widths = np.where(widths > 0.0, widths, 1.0)
    row_cdf = left_levels + ((threshold_grid - left_values) / safe_widths) * (
        right_levels - left_levels
    )
    row_cdf = np.where(
        threshold_grid < predictions[:, :1],
        levels[0] / 2.0,
        row_cdf,
    )
    row_cdf = np.where(
        threshold_grid > predictions[:, -1:],
        (1.0 + levels[-1]) / 2.0,
        row_cdf,
    )
    forecast_cdf = np.mean(row_cdf, axis=0)
    observed_cdf = np.searchsorted(np.sort(y), threshold_values, side="right") / n_rows

    # This is the share of forecast rows that use either tail approximation.
    extrapolated_fraction = np.mean(
        (threshold_grid < predictions[:, :1]) | (threshold_grid > predictions[:, -1:]),
        axis=0,
    )

    return MarginalCalibrationResult(
        thresholds=threshold_values,
        forecast_cdf=forecast_cdf,
        observed_cdf=observed_cdf,
        difference=forecast_cdf - observed_cdf,
        extrapolated_fraction=extrapolated_fraction,
    )

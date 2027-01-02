from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from probcast._validation import (
    check_sharpness_quantile_inputs,
    check_sharpness_sample_inputs,
)


@dataclass(frozen=True)
class SharpnessResult:
    """Central prediction interval widths evaluated over forecast times."""

    levels: NDArray[np.float64]
    widths: NDArray[np.float64]
    mean_width: NDArray[np.float64]


def sharpness_from_samples(
    samples: ArrayLike,
    levels: ArrayLike = (0.5, 0.9),
    *,
    nan_policy: str = "raise",
) -> SharpnessResult:
    """
    Compute central prediction interval widths from forecast samples.

    Each interval is formed from empirical quantiles using NumPy's linear
    quantile method. Rows containing NaNs can be omitted as a whole.

    :param samples: array-like of shape (n_times, n_samples)
        Forecast samples for each time, with at least one sample per time.
    :param levels: array-like of shape (n_levels,), default=(0.5, 0.9)
        Strictly increasing central interval levels in (0, 1).
    :param nan_policy: {"raise", "omit"}, default="raise"
        Raise on NaN values or omit every row containing a NaN.

    :return SharpnessResult:
        Central interval levels, widths for each time and level, and the
        mean width across times for each level.

    :raises TypeError: If an input cannot be converted to a float array.
    :raises ValueError: If shapes or levels are invalid, values are
        non-finite, the NaN policy is unsupported, or no rows remain after
        omission.
    :raises OverflowError: If an interval width is not representable as a
        finite float.

    Examples
    --------
    >>> result = sharpness_from_samples([[0, 1, 2, 3]])
    >>> result.widths
    array([[1.5, 2.7]])
    """
    values, central_levels = check_sharpness_sample_inputs(samples, levels, nan_policy)

    lower_probabilities = (1.0 - central_levels) / 2.0
    upper_probabilities = (1.0 + central_levels) / 2.0
    lower = np.quantile(values, lower_probabilities, axis=1, method="linear")
    upper = np.quantile(values, upper_probabilities, axis=1, method="linear")
    widths = _interval_widths(upper.T, lower.T)

    return SharpnessResult(
        levels=central_levels,
        widths=widths,
        mean_width=_mean_width(widths),
    )


def sharpness_from_quantiles(
    quantile_values: ArrayLike,
    quantile_levels: ArrayLike,
    levels: ArrayLike = (0.5, 0.9),
    *,
    nan_policy: str = "raise",
    sort_quantiles: bool = False,
) -> SharpnessResult:
    """
    Compute central prediction interval widths from forecast quantiles.

    Each central interval uses the exact lower and upper quantile levels it
    requires; no interpolation or extrapolation is performed. Rows containing
    NaNs can be omitted as a whole.

    :param quantile_values: array-like of shape (n_times, n_quantiles)
        Forecast values for the supplied quantile levels.
    :param quantile_levels: array-like of shape (n_quantiles,)
        Strictly increasing quantile levels in (0, 1).
    :param levels: array-like of shape (n_levels,), default=(0.5, 0.9)
        Strictly increasing central interval levels in (0, 1).
    :param nan_policy: {"raise", "omit"}, default="raise"
        Raise on NaN values or omit every row containing a NaN.
    :param sort_quantiles: bool, default=False
        Sort each row of forecast values instead of rejecting crossings.

    :return SharpnessResult:
        Central interval levels, widths for each time and level, and the
        mean width across times for each level.

    :raises TypeError: If an input cannot be converted to a float array or
        ``sort_quantiles`` is not a bool.
    :raises ValueError: If shapes or levels are invalid, a required quantile
        level is missing, values are non-finite, forecasts cross, the NaN
        policy is unsupported, or no rows remain after omission.
    :raises OverflowError: If an interval width is not representable as a
        finite float.

    Examples
    --------
    >>> result = sharpness_from_quantiles(
    ...     [[0, 1, 5, 8]], [0.05, 0.25, 0.75, 0.95], [0.5, 0.9]
    ... )
    >>> result.widths
    array([[4., 8.]])
    """
    predictions, supplied_levels, central_levels = check_sharpness_quantile_inputs(
        quantile_values,
        quantile_levels,
        levels,
        nan_policy,
        sort_quantiles,
    )
    if sort_quantiles:
        predictions = np.sort(predictions, axis=1)

    lower_indices = _find_required_quantiles(
        supplied_levels, (1.0 - central_levels) / 2.0
    )
    upper_indices = _find_required_quantiles(
        supplied_levels, (1.0 + central_levels) / 2.0
    )
    widths = _interval_widths(
        predictions[:, upper_indices], predictions[:, lower_indices]
    )

    return SharpnessResult(
        levels=central_levels,
        widths=widths,
        mean_width=_mean_width(widths),
    )


def _find_required_quantiles(
    quantile_levels: NDArray[np.float64], targets: NDArray[np.float64]
) -> NDArray[np.intp]:
    indices = np.empty(targets.size, dtype=np.intp)
    for index, target in enumerate(targets):
        matches = np.flatnonzero(
            np.isclose(quantile_levels, target, rtol=1e-12, atol=1e-12)
        )
        if matches.size == 0:
            raise ValueError(
                "quantile_levels must include the exact required level "
                f"{target:.15g} (within floating-point tolerance)"
            )
        indices[index] = matches[np.argmin(np.abs(quantile_levels[matches] - target))]
    return indices


def _interval_widths(
    upper: NDArray[np.float64], lower: NDArray[np.float64]
) -> NDArray[np.float64]:
    with np.errstate(over="ignore"):
        widths = upper - lower
    if not np.isfinite(widths).all():
        raise OverflowError("interval width is not representable as a finite float")
    return widths


def _mean_width(widths: NDArray[np.float64]) -> NDArray[np.float64]:
    max_widths = np.max(widths, axis=0)
    means = np.zeros(max_widths.shape, dtype=float)
    nonzero = max_widths > 0.0
    means[nonzero] = max_widths[nonzero] * np.mean(
        widths[:, nonzero] / max_widths[nonzero], axis=0
    )
    return means

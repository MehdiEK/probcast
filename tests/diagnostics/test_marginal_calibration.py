from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from probcast.diagnostics import (
    MarginalCalibrationResult,
    marginal_calibration_from_quantiles,
    marginal_calibration_from_samples,
)


def test_marginal_calibration_from_samples_returns_known_curves():
    """Average empirical ensemble CDFs and observed indicators."""
    result = marginal_calibration_from_samples(
        [0.0, 2.0],
        [[-1.0, 1.0], [1.0, 3.0]],
        thresholds=[0.0, 1.0, 2.0],
    )

    assert isinstance(result, MarginalCalibrationResult)
    np.testing.assert_array_equal(result.thresholds, [0.0, 1.0, 2.0])
    np.testing.assert_allclose(result.forecast_cdf, [0.25, 0.75, 0.75])
    np.testing.assert_allclose(result.observed_cdf, [0.5, 0.5, 1.0])
    np.testing.assert_allclose(result.difference, [-0.25, 0.25, -0.25])
    np.testing.assert_array_equal(result.extrapolated_fraction, [0.0, 0.0, 0.0])
    with pytest.raises(FrozenInstanceError):
        result.thresholds = np.array([1.0])


def test_marginal_calibration_from_samples_defaults_to_sorted_unique_observations():
    """Use sorted unique observations as thresholds by default."""
    result = marginal_calibration_from_samples([2.0, 1.0, 2.0], [[0], [1], [3]])

    np.testing.assert_array_equal(result.thresholds, [1.0, 2.0])
    np.testing.assert_allclose(result.forecast_cdf, [2 / 3, 2 / 3])
    np.testing.assert_allclose(result.observed_cdf, [1 / 3, 1.0])


def test_marginal_calibration_from_quantiles_interpolates_and_extrapolates():
    """Interpolate quantile CDFs and apply the specified tail approximation."""
    result = marginal_calibration_from_quantiles(
        [0.0, 2.0],
        [[0.0, 2.0], [1.0, 3.0]],
        [0.2, 0.8],
        thresholds=[-1.0, 0.5, 2.5, 4.0],
    )

    np.testing.assert_allclose(result.forecast_cdf, [0.1, 0.225, 0.775, 0.9])
    np.testing.assert_allclose(result.observed_cdf, [0.0, 0.5, 1.0, 1.0])
    np.testing.assert_allclose(result.difference, [0.1, -0.275, -0.225, -0.1])
    np.testing.assert_allclose(result.extrapolated_fraction, [1.0, 0.5, 0.5, 1.0])


def test_marginal_calibration_from_quantiles_uses_highest_level_for_ties():
    """Map repeated forecast values to the highest corresponding level."""
    result = marginal_calibration_from_quantiles(
        [1.0],
        [[0.0, 1.0, 1.0, 2.0]],
        [0.1, 0.3, 0.7, 0.9],
        thresholds=[0.5, 1.0],
    )

    np.testing.assert_allclose(result.forecast_cdf, [0.4, 0.7])


def test_marginal_calibration_from_quantiles_matches_rowwise_reference():
    """Combine differently placed knots and tied values across forecast rows."""
    y_true = [-1.0, 0.5, 2.0]
    predictions = np.array(
        [[0.0, 0.0, 1.0, 3.0], [-2.0, 0.0, 0.0, 1.0], [0.0, 1.0, 1.0, 1.0]]
    )
    levels = np.array([0.1, 0.3, 0.6, 0.9])
    thresholds = np.array([-3.0, -2.0, -1.0, 0.0, 0.5, 1.0, 2.0, 3.0, 4.0])

    result = marginal_calibration_from_quantiles(
        y_true, predictions, levels, thresholds=thresholds
    )

    row_cdfs = []
    row_extrapolations = []
    for row in predictions:
        unique_values, inverse = np.unique(row, return_inverse=True)
        highest_levels = np.zeros(unique_values.size)
        np.maximum.at(highest_levels, inverse, levels)
        row_cdf = np.interp(thresholds, unique_values, highest_levels)
        row_cdf[thresholds < unique_values[0]] = levels[0] / 2
        row_cdf[thresholds > unique_values[-1]] = (1 + levels[-1]) / 2
        row_cdfs.append(row_cdf)
        row_extrapolations.append(
            (thresholds < unique_values[0]) | (thresholds > unique_values[-1])
        )

    np.testing.assert_allclose(result.forecast_cdf, np.mean(row_cdfs, axis=0))
    np.testing.assert_allclose(
        result.extrapolated_fraction, np.mean(row_extrapolations, axis=0)
    )


@pytest.mark.parametrize("shift, sign", [(1.0, -1), (-1.0, 1)])
def test_marginal_calibration_from_quantiles_respects_forecast_shift(shift, sign):
    """Shifted-up forecasts are under the observed CDF; shifted-down are over."""
    observations = np.linspace(-2.0, 2.0, 101)
    levels = np.array([0.1, 0.5, 0.9])
    predictions = np.broadcast_to(
        np.array([-1.28155157, 0.0, 1.28155157]) + shift,
        (observations.size, levels.size),
    )

    result = marginal_calibration_from_quantiles(
        observations, predictions, levels, thresholds=[-1.0, 0.0, 1.0]
    )

    if sign < 0:
        assert np.all(result.difference <= 1e-12)
    else:
        assert np.all(result.difference >= -1e-12)


def test_marginal_calibration_from_quantiles_sorts_crossings_when_requested():
    """Reject crossings by default and sort rows when explicitly requested."""
    with pytest.raises(ValueError, match="quantiles must be non-decreasing"):
        marginal_calibration_from_quantiles([1.0], [[2.0, 0.0]], [0.25, 0.75])

    result = marginal_calibration_from_quantiles(
        [1.0], [[2.0, 0.0]], [0.25, 0.75], sort_quantiles=True
    )

    np.testing.assert_allclose(result.forecast_cdf, [0.5])


@pytest.mark.parametrize(
    ("function", "args", "kwargs", "message"),
    [
        (
            marginal_calibration_from_samples,
            ([0.0], [[1.0, 2.0]]),
            {"thresholds": [[1.0]]},
            "thresholds must be 1-D",
        ),
        (
            marginal_calibration_from_samples,
            ([0.0], [[1.0, 2.0]]),
            {"thresholds": [np.inf]},
            "thresholds must contain only finite",
        ),
        (
            marginal_calibration_from_samples,
            ([0.0], [[1.0, 2.0]]),
            {"nan_policy": "ignore"},
            "nan_policy must be",
        ),
        (
            marginal_calibration_from_quantiles,
            ([0.0], [[1.0, 2.0]], [0.25]),
            {},
            "y_pred must have shape",
        ),
        (
            marginal_calibration_from_quantiles,
            ([0.0], [[2.0, 1.0]], [0.25, 0.75]),
            {},
            "quantiles must be non-decreasing",
        ),
        (
            marginal_calibration_from_quantiles,
            ([np.nan], [[1.0]], [0.5]),
            {},
            "must not contain NaN",
        ),
    ],
)
def test_marginal_calibration_rejects_invalid_inputs(function, args, kwargs, message):
    """Report malformed thresholds, shapes, policies, and forecast rows."""
    with pytest.raises(ValueError, match=message):
        function(*args, **kwargs)


@pytest.mark.parametrize(
    ("function", "valid_args", "all_nan_args"),
    [
        (
            marginal_calibration_from_samples,
            ([0.0, np.nan, 2.0], [[0.0], [1.0], [np.nan]]),
            ([np.nan], [[np.nan]]),
        ),
        (
            marginal_calibration_from_quantiles,
            ([0.0, np.nan, 2.0], [[0.0], [1.0], [np.nan]], [0.5]),
            ([np.nan], [[np.nan]], [0.5]),
        ),
    ],
)
def test_marginal_calibration_nan_policy_omits_complete_rows(
    function, valid_args, all_nan_args
):
    """Omit rows with NaNs and reject inputs with no complete rows."""
    result = function(*valid_args, nan_policy="omit")

    np.testing.assert_array_equal(result.thresholds, [0.0])
    with pytest.raises(ValueError, match="no observations remain"):
        function(*all_nan_args, nan_policy="omit")

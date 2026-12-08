import numpy as np
import pytest
from scipy.stats import norm

from probcast.metrics.crps import crps_from_quantiles


def test_crps_from_quantiles_constant_forecasts_equal_absolute_error():
    """Extending a constant quantile forecast integrates to absolute error."""
    y_true = [3.0, -2.0]
    predictions = [[1.0, 1.0, 1.0], [-4.0, -4.0, -4.0]]

    result = crps_from_quantiles(y_true, predictions, [0.1, 0.5, 0.9], reduction="none")

    np.testing.assert_allclose(result, [2.0, 2.0])


def _normal_crps(y: float, mu: float, sigma: float) -> float:
    z = (y - mu) / sigma
    return sigma * (
        z * (2.0 * norm.cdf(z) - 1.0) + 2.0 * norm.pdf(z) - 1.0 / np.sqrt(np.pi)
    )


def _normal_quantile_crps(level_count: int, mu: float, sigma: float) -> float:
    levels = np.linspace(0.01, 0.99, level_count)
    forecasts = mu + sigma * norm.ppf(levels)
    return crps_from_quantiles([0.7], [forecasts], levels, reduction="none")[0]


def test_crps_from_quantiles_approximates_closed_form_normal_crps():
    """Approximate the closed-form CRPS for exact normal quantiles."""
    expected = _normal_crps(0.7, 0.3, 1.2)

    assert _normal_quantile_crps(99, 0.3, 1.2) == pytest.approx(expected, abs=2e-3)
    assert _normal_quantile_crps(999, 0.3, 1.2) == pytest.approx(expected, abs=5e-5)


def test_crps_from_quantiles_error_decreases_with_a_denser_grid():
    """Converge toward the normal CRPS as quantile resolution increases."""
    expected = _normal_crps(-0.4, 0.2, 0.8)
    coarse_error = abs(_normal_quantile_crps(21, 0.2, 0.8) - expected)
    fine_error = abs(_normal_quantile_crps(201, 0.2, 0.8) - expected)

    assert fine_error < coarse_error


def test_crps_from_quantiles_sharp_calibrated_forecast_beats_wider_forecast():
    """Prefer the true normal quantiles over a widened calibrated forecast."""
    rng = np.random.default_rng(2026)
    levels = np.linspace(0.05, 0.95, 19)
    y_true = rng.standard_normal(10_000)
    calibrated = np.broadcast_to(norm.ppf(levels), (y_true.size, levels.size))
    wider = 1.5 * calibrated

    calibrated_score = crps_from_quantiles(y_true, calibrated, levels)
    wider_score = crps_from_quantiles(y_true, wider, levels)

    assert calibrated_score < wider_score


@pytest.mark.parametrize(
    ("y_true", "prediction"),
    [(3.0, 1.0), (1.0, 3.0), (2.0, 2.0)],
)
def test_crps_from_quantiles_single_level_extension_matches_absolute_error(
    y_true, prediction
):
    """One extended quantile integrates to absolute error for any level."""
    level = 0.2
    left_endpoint = max(prediction - y_true, 0.0)
    right_endpoint = max(y_true - prediction, 0.0)
    at_level = max(level * (y_true - prediction), (level - 1.0) * (y_true - prediction))
    derived = 2.0 * (
        0.5 * level * (left_endpoint + at_level)
        + 0.5 * (1.0 - level) * (at_level + right_endpoint)
    )

    result = crps_from_quantiles([y_true], [[prediction]], [level], reduction="none")

    assert result[0] == pytest.approx(abs(y_true - prediction))
    assert result[0] == pytest.approx(derived)


def test_crps_from_quantiles_truncate_does_not_exceed_extended_score():
    """Omitting nonnegative tail integrals cannot increase the score."""
    y_true = [0.0, 1.0]
    predictions = [[-1.0, 0.0, 1.0], [-2.0, 0.5, 2.0]]
    levels = [0.2, 0.5, 0.8]

    extended = crps_from_quantiles(y_true, predictions, levels, reduction="none")
    truncated = crps_from_quantiles(
        y_true, predictions, levels, tails="truncate", reduction="none"
    )

    assert np.all(truncated <= extended)


def test_crps_from_quantiles_reductions_and_single_observation_shape():
    """Return one value per observation or a scalar mean as requested."""
    y_true = [1.0]
    predictions = [[0.0, 2.0]]
    levels = [0.25, 0.75]

    per_observation = crps_from_quantiles(y_true, predictions, levels, reduction="none")
    mean = crps_from_quantiles(y_true, predictions, levels, reduction="mean")

    assert per_observation.shape == (1,)
    assert isinstance(mean, float)
    assert mean == pytest.approx(per_observation[0])


def test_crps_from_quantiles_propagates_nan_inputs():
    """Propagate NaNs per observation in the same way as other scores."""
    result = crps_from_quantiles(
        [0.0, np.nan],
        [[-1.0, 1.0], [-1.0, 1.0]],
        [0.25, 0.75],
        reduction="none",
    )

    assert np.isfinite(result[0])
    assert np.isnan(result[1])


@pytest.mark.parametrize(
    ("y_true", "y_pred", "levels", "kwargs", "message"),
    [
        ([0], [[0, 1]], [0.5], {}, "shape"),
        ([0], [[0, 1]], [0.75, 0.25], {}, "strictly increasing"),
        ([0], [[0]], [1.0], {}, "strictly increasing"),
        ([0], [[1, 0]], [0.25, 0.75], {}, "must be nondecreasing"),
        ([0], [[0]], [0.5], {"tails": "unknown"}, "tails must be"),
        ([0], [[0]], [0.5], {"reduction": "sum"}, "reduction must be"),
    ],
)
def test_crps_from_quantiles_rejects_invalid_inputs_and_options(
    y_true, y_pred, levels, kwargs, message
):
    """Reject malformed inputs, crossing forecasts, and unknown options."""
    with pytest.raises(ValueError, match=message):
        crps_from_quantiles(y_true, y_pred, levels, **kwargs)


def test_crps_from_quantiles_sorts_crossing_forecasts_when_requested():
    """Sort each crossing forecast row when explicitly requested."""
    result = crps_from_quantiles(
        [0.0], [[2.0, -1.0]], [0.25, 0.75], sort_quantiles=True
    )
    sorted_result = crps_from_quantiles([0.0], [[-1.0, 2.0]], [0.25, 0.75])

    assert result == pytest.approx(sorted_result)


def test_crps_from_quantiles_requires_boolean_sort_option():
    """Reject truthy values that are not actual booleans."""
    with pytest.raises(TypeError, match="sort_quantiles must be a bool"):
        crps_from_quantiles([0.0], [[0.0]], [0.5], sort_quantiles=1)

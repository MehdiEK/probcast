from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from probcast.diagnostics import (
    SharpnessResult,
    sharpness_from_quantiles,
    sharpness_from_samples,
)


def test_sharpness_from_samples_returns_linear_central_interval_widths():
    """Use NumPy's linear empirical quantiles at each time."""
    result = sharpness_from_samples([[0, 1, 2, 3], [0, 2, 4, 6]])

    assert isinstance(result, SharpnessResult)
    np.testing.assert_array_equal(result.levels, [0.5, 0.9])
    np.testing.assert_allclose(result.widths, [[1.5, 2.7], [3.0, 5.4]])
    np.testing.assert_allclose(result.mean_width, [2.25, 4.05])
    assert result.widths.shape == (2, 2)
    with pytest.raises(FrozenInstanceError):
        result.levels = np.array([0.5])


def test_sharpness_from_quantiles_uses_required_exact_levels():
    """Compute widths from supplied quantiles without interpolation."""
    result = sharpness_from_quantiles(
        [[0, 1, 5, 8], [2, 3, 7, 10]],
        [0.05, 0.25, 0.75, 0.95],
    )

    np.testing.assert_array_equal(result.levels, [0.5, 0.9])
    np.testing.assert_array_equal(result.widths, [[4.0, 8.0], [4.0, 8.0]])
    np.testing.assert_array_equal(result.mean_width, [4.0, 8.0])


def test_sharpness_from_quantiles_accepts_floating_point_level_differences():
    """Match calculated central endpoints within floating-point tolerance."""
    result = sharpness_from_quantiles(
        [[0.0, 1.0]],
        [0.05000000000001, 0.94999999999999],
        [0.9],
    )

    np.testing.assert_array_equal(result.widths, [[1.0]])


def test_sharpness_from_quantiles_requires_both_endpoint_levels():
    """Report the exact requested endpoint when it is absent."""
    with pytest.raises(ValueError, match=r"exact required level 0\.05"):
        sharpness_from_quantiles([[0.0, 1.0]], [0.25, 0.75], [0.9])


@pytest.mark.parametrize(
    "levels",
    [
        [],
        [[0.5]],
        [0.0],
        [1.0],
        [0.5, 0.5],
        [0.9, 0.5],
        [np.nan],
    ],
)
def test_sharpness_rejects_invalid_central_levels(levels):
    """Require finite, strictly increasing central levels in the unit range."""
    with pytest.raises(ValueError):
        sharpness_from_samples([[0.0, 1.0]], levels)


@pytest.mark.parametrize(
    ("function", "args"),
    [
        (sharpness_from_samples, ([[0.0, np.nan]],)),
        (sharpness_from_quantiles, ([[0.0, np.nan]], [0.5])),
    ],
)
def test_sharpness_rejects_nan_by_default(function, args):
    """Reject NaNs unless complete forecast rows are explicitly omitted."""
    with pytest.raises(ValueError, match="must not contain NaN"):
        function(*args, levels=[0.5])


def test_sharpness_omits_complete_nan_rows_and_rejects_all_nan_rows():
    """Summarize only complete times under the omit policy."""
    result = sharpness_from_samples(
        [[0.0, 2.0], [np.nan, 3.0], [1.0, 5.0]],
        [0.5],
        nan_policy="omit",
    )

    np.testing.assert_array_equal(result.widths, [[1.0], [2.0]])
    np.testing.assert_array_equal(result.mean_width, [1.5])
    with pytest.raises(ValueError, match="no observations remain"):
        sharpness_from_samples([[np.nan]], nan_policy="omit")


def test_sharpness_from_quantiles_omits_complete_nan_rows():
    """Omit an entire time when any supplied quantile is NaN."""
    result = sharpness_from_quantiles(
        [[0.0, 2.0], [np.nan, 3.0], [1.0, 5.0]],
        [0.25, 0.75],
        [0.5],
        nan_policy="omit",
    )

    np.testing.assert_array_equal(result.widths, [[2.0], [4.0]])
    np.testing.assert_array_equal(result.mean_width, [3.0])


def test_sharpness_from_quantiles_handles_crossings_consistently():
    """Reject crossing forecasts by default and sort rows on request."""
    args = ([[2.0, 0.0]], [0.25, 0.75], [0.5])
    with pytest.raises(ValueError, match="must be non-decreasing"):
        sharpness_from_quantiles(*args)

    result = sharpness_from_quantiles(*args, sort_quantiles=True)

    np.testing.assert_array_equal(result.widths, [[2.0]])


def test_sharpness_returns_zero_width_for_identical_endpoints():
    """Allow identical sample values and quantiles to produce zero width."""
    samples = sharpness_from_samples([[2.0, 2.0, 2.0]], [0.5])
    quantiles = sharpness_from_quantiles([[2.0, 2.0]], [0.25, 0.75], [0.5])

    np.testing.assert_array_equal(samples.widths, [[0.0]])
    np.testing.assert_array_equal(quantiles.widths, [[0.0]])
    np.testing.assert_array_equal(samples.mean_width, [0.0])


def test_sharpness_rejects_invalid_shapes_and_policies():
    """Require non-empty two-dimensional forecasts and a supported policy."""
    with pytest.raises(ValueError, match="must be 2-D"):
        sharpness_from_samples([1.0, 2.0])
    with pytest.raises(ValueError, match="at least one time"):
        sharpness_from_samples(np.empty((0, 2)))
    with pytest.raises(ValueError, match="at least one forecast value"):
        sharpness_from_samples(np.empty((2, 0)))
    with pytest.raises(ValueError, match="nan_policy must be"):
        sharpness_from_samples([[1.0]], nan_policy="ignore")


def test_sharpness_from_quantiles_requires_one_column_per_quantile_level():
    """Reject mismatched quantile value and level dimensions."""
    with pytest.raises(ValueError, match="one column per quantile level"):
        sharpness_from_quantiles([[0.0, 1.0]], [0.25], [0.5])

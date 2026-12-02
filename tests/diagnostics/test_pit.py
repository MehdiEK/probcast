from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from scipy.stats import norm

from probcast.diagnostics import PitHistogram, pit_histogram, pit_values


def test_pit_values_interpolates_between_forecast_quantiles():
    """Interpolate linearly between forecast values and their CDF levels."""
    values = pit_values(
        [0.0, 1.0, 2.0],
        [[-1.0, 1.0], [0.0, 4.0], [1.0, 3.0]],
        [0.2, 0.8],
    )

    np.testing.assert_allclose(values, [0.5, 0.35, 0.5])


def test_pit_values_assigns_exact_quantiles_and_handles_one_or_two_levels():
    """Map exact forecast values to their level and support small quantile grids."""
    np.testing.assert_allclose(
        pit_values([0.0, 1.0, 2.0], [[0.0, 2.0]] * 3, [0.25, 0.75]),
        [0.25, 0.5, 0.75],
    )
    np.testing.assert_allclose(
        pit_values([-1.0, 0.0, 1.0], [[0.0]] * 3, [0.4], tails="clip"),
        [0.4, 0.4, 0.4],
    )


def test_pit_values_randomizes_observations_on_flat_segments():
    """Randomize tied forecast values over their complete level interval."""
    values = pit_values(
        [2.0, 2.0],
        [[2.0, 2.0, 2.0], [2.0, 2.0, 2.0]],
        [0.1, 0.4, 0.9],
        random_state=12,
    )

    assert np.all((0.1 <= values) & (values <= 0.9))
    assert not np.array_equal(values[0], values[1])


@pytest.mark.parametrize(
    ("tails", "lower", "upper"),
    [
        ("uniform", 0.0, 1.0),
        ("clip", 0.2, 0.8),
    ],
)
def test_pit_values_handles_both_tails(tails, lower, upper):
    """Assign observations beyond both forecast extremes using the tail policy."""
    values = pit_values(
        [-1.0, 2.0],
        [[0.0, 1.0], [0.0, 1.0]],
        [0.2, 0.8],
        tails=tails,
        random_state=3,
    )

    assert lower <= values[0] <= 0.2
    assert 0.8 <= values[1] <= upper
    if tails == "clip":
        np.testing.assert_array_equal(values, [0.2, 0.8])


def test_pit_values_repeats_randomized_results_for_a_seed():
    """Use a seeded generator for reproducible randomized PIT values."""
    args = ([0.0, -2.0], [[0.0, 1.0], [0.0, 1.0]], [0.25, 0.75])

    np.testing.assert_array_equal(
        pit_values(*args, random_state=42),
        pit_values(*args, random_state=42),
    )


def test_pit_values_rejects_crossing_quantiles_or_sorts_rows_on_request():
    """Reject forecast crossings unless row sorting is explicitly requested."""
    with pytest.raises(ValueError, match="quantiles must be non-decreasing"):
        pit_values([1.0], [[2.0, 0.0]], [0.25, 0.75])

    np.testing.assert_allclose(
        pit_values([1.0], [[2.0, 0.0]], [0.25, 0.75], sort_quantiles=True),
        [0.5],
    )


@pytest.mark.parametrize(
    ("y_true", "y_pred", "levels", "message"),
    [
        ([np.nan], [[0.0]], [0.5], "y_true must contain only finite values"),
        ([0.0], [[np.nan]], [0.5], "y_pred must contain only finite values"),
        ([0.0], [[0.0]], [0.5, 0.75], "y_pred must have shape"),
        ([0.0], [[0.0, 1.0]], [0.75, 0.25], "strictly increasing"),
    ],
)
def test_pit_values_rejects_invalid_inputs(y_true, y_pred, levels, message):
    """Propagate shape and level validation and reject non-finite PIT inputs."""
    with pytest.raises(ValueError, match=message):
        pit_values(y_true, y_pred, levels)


def test_pit_values_rejects_invalid_tail_policy_and_sort_option():
    """Require supported tail and crossing policies."""
    with pytest.raises(ValueError, match="tails must be"):
        pit_values([0.0], [[0.0]], [0.5], tails="zero")
    with pytest.raises(TypeError, match="sort_quantiles must be a bool"):
        pit_values([0.0], [[0.0]], [0.5], sort_quantiles=1)


def test_pit_histogram_returns_counts_density_edges_and_expected_count():
    """Normalize histogram density so a uniform PIT has density one."""
    result = pit_histogram(
        [-1.0, 0.0, 0.5, 1.0, 2.0],
        [[0.0, 0.5, 1.0]] * 5,
        [0.25, 0.5, 0.75],
        n_bins=4,
        tails="clip",
    )

    assert isinstance(result, PitHistogram)
    np.testing.assert_array_equal(result.counts, [0, 2, 1, 2])
    np.testing.assert_allclose(result.density, [0.0, 1.6, 0.8, 1.6])
    np.testing.assert_allclose(result.bin_edges, [0.0, 0.25, 0.5, 0.75, 1.0])
    assert result.n_obs == 5
    assert result.expected_count == 1.25
    with pytest.raises(FrozenInstanceError):
        result.n_obs = 5


def test_pit_histogram_warns_when_bins_exceed_quantile_resolution():
    """Warn when histogram bins exceed the q + 1 resolvable regions."""
    with pytest.warns(UserWarning, match="cannot resolve structure finer"):
        pit_histogram([0.0], [[0.0]], [0.5], n_bins=3)


def test_pit_histogram_sorts_crossing_rows_when_requested():
    """Apply the crossing option consistently to histogram calculations."""
    result = pit_histogram(
        [1.0], [[2.0, 0.0]], [0.25, 0.75], n_bins=2, sort_quantiles=True
    )

    np.testing.assert_array_equal(result.counts, [0, 1])


def test_pit_histogram_rejects_non_positive_or_non_integer_bin_counts():
    """Require a positive integer number of bins."""
    for n_bins in (0, -1, 1.5, True):
        with pytest.raises(ValueError, match="n_bins must be a positive integer"):
            pit_histogram([0.0], [[0.0]], [0.5], n_bins=n_bins)


def test_pit_histogram_converts_to_dataframe():
    """Expose histogram values as a dataframe without eager pandas import."""
    frame = pit_histogram(
        [0.0, 1.0], [[0.0, 2.0], [0.0, 2.0]], [0.25, 0.75], n_bins=2
    ).to_frame()

    assert list(frame.columns) == [
        "bin_left",
        "bin_right",
        "counts",
        "density",
        "expected_count",
    ]
    assert frame["counts"].sum() == 2


def test_pit_histogram_calibrated_normal_is_approximately_uniform():
    """Produce near-uniform densities for calibrated forecasts on a fine grid."""
    rng = np.random.default_rng(2026)
    levels = np.linspace(0.01, 0.99, 99)
    observations = rng.standard_normal(30_000)
    forecasts = np.broadcast_to(norm.ppf(levels), (observations.size, levels.size))

    result = pit_histogram(
        observations, forecasts, levels, n_bins=10, random_state=10
    )

    assert np.all(np.abs(result.density - 1.0) < 0.08)


def test_pit_histogram_miscalibration_shapes():
    """Show U-shaped, inverted-U, and left-skewed histograms for misspecification."""
    rng = np.random.default_rng(2027)
    observations = rng.standard_normal(40_000)
    levels = np.linspace(0.01, 0.99, 99)
    standard_quantiles = norm.ppf(levels)

    def normalizer(multiplier, shift=0.0):
        return np.broadcast_to(
            multiplier * standard_quantiles + shift,
            (observations.size, levels.size),
        )

    narrow = pit_histogram(
        observations, normalizer(0.5), levels, n_bins=10, random_state=1
    ).density
    wide = pit_histogram(
        observations, normalizer(1.5), levels, n_bins=10, random_state=1
    ).density
    biased = pit_histogram(
        observations, normalizer(1.0, 1.0), levels, n_bins=10, random_state=1
    ).density

    assert narrow[0] > narrow[4] and narrow[-1] > narrow[5]
    assert wide[4] > wide[0] and wide[5] > wide[-1]
    assert biased[0] > biased[-1]

import numpy as np
import pytest

from probcast.metrics.crps import crps_ensemble


@pytest.mark.parametrize(
    ("y", "ens", "fair", "expected"),
    [
        (0, [0, 2], False, 0.5),
        (0, [0, 2], True, 0.0),
        (2, [1, 2, 4], False, 1.0 / 3.0),
        (2, [1, 2, 4], True, 0.0),
    ],
)
def test_crps_ensemble_matches_known_values(y, ens, fair, expected):
    """Compute both empirical estimators from hand-calculated examples."""
    assert crps_ensemble(y, ens, fair=fair) == pytest.approx(expected)


def test_crps_ensemble_vectorizes_over_leading_dimensions():
    """Return one score per observation while preserving leading dimensions."""
    result = crps_ensemble([[0, 2], [1, 3]], [[[0, 2], [1, 3]], [[0, 2], [1, 3]]])

    np.testing.assert_allclose(result, [[0.5, 0.5], [0.5, 0.5]])


def test_crps_ensemble_returns_float_for_scalar_observation():
    """Return a Python scalar when the observation is scalar."""
    result = crps_ensemble(0, np.array([0, 2], dtype=np.float32))

    assert isinstance(result, float)
    assert result == pytest.approx(0.5)


def test_crps_ensemble_converts_inputs_without_mutating_them():
    """Use float64 computation and leave the caller's member order unchanged."""
    observations = np.array([0], dtype=np.int32)
    members = np.array([[2, 0]], dtype=np.float32)
    original_members = members.copy()

    result = crps_ensemble(observations, members)

    assert result.dtype == np.dtype(np.float64)
    np.testing.assert_array_equal(members, original_members)


@pytest.mark.parametrize(
    ("y", "ens", "message"),
    [
        ([0, 1], [[0, 1]], "leading dimensions must match"),
        (0, 1, "ens must have at least 1 dimension"),
        (0, [], "at least one ensemble member"),
        ([0, 1], [[0, 1], [1, 2, 3]], "convertible to a float array"),
        (0, [np.inf], "ens must not contain infinite values"),
        (np.inf, [0], "y_true must not contain infinite values"),
    ],
)
def test_crps_ensemble_rejects_invalid_inputs(y, ens, message):
    """Raise a clear error for malformed shapes and invalid values."""
    with pytest.raises((TypeError, ValueError), match=message):
        crps_ensemble(y, ens)


def test_crps_ensemble_fair_estimator_requires_two_members():
    """Reject the undefined fair estimator when only one member is present."""
    with pytest.raises(ValueError, match="at least two ensemble members"):
        crps_ensemble(0, [1], fair=True)


def test_crps_ensemble_requires_boolean_fair_option():
    """Reject values that merely happen to be truthy or falsey."""
    with pytest.raises(TypeError, match="fair must be a bool"):
        crps_ensemble(0, [0, 1], fair=1)


def test_crps_ensemble_propagates_nan_per_observation():
    """Propagate NaN only to rows containing a NaN observation or member."""
    result = crps_ensemble([0, np.nan, 2], [[0, 2], [0, 2], [1, np.nan]])

    assert result[0] == pytest.approx(0.5)
    assert np.isnan(result[1:]).all()

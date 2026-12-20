import warnings

import numpy as np
import pytest
from scipy.stats import norm, t, ttest_1samp

from probcast.stats import DMResult, dm_test


def test_known_case_without_hln():
    """Check hand-computed statistic and mean for a zero-lag, normal-reference test."""
    result = dm_test([4, 4, 4], [2, 7, 7], lags=0, hln=False)

    assert result.stat == pytest.approx(-2 * np.sqrt(6) / 5, abs=1e-6)
    assert result.mean_diff == pytest.approx(-4 / 3, abs=1e-12)
    assert result.n == 3
    assert result.lags == 0


@pytest.mark.parametrize(
    ("alternative", "expected_p"),
    [
        ("two-sided", 2 * t.sf(0.8, df=2)),
        ("less", t.cdf(-0.8, df=2)),
        ("greater", t.sf(-0.8, df=2)),
    ],
)
def test_known_case_with_hln_and_alternatives(alternative, expected_p):
    """Check the -0.8 HLN statistic and each SciPy Student-t p-value."""
    result = dm_test([4, 4, 4], [2, 7, 7], lags=0, hln=True, alternative=alternative)

    assert result.stat == pytest.approx(-0.8, abs=1e-12)
    assert result.p_value == pytest.approx(expected_p, abs=1e-4)


@pytest.mark.parametrize(
    ("lags", "expected_stat"),
    [(0, np.sqrt(20)), (1, 4.0), (2, np.sqrt(300 / 17))],
)
def test_known_bartlett_variance_cases(lags, expected_stat):
    """Verify known Bartlett-HAC variances and statistics for lags zero through two."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = dm_test([1, 2, 3, 4], [0, 0, 0, 0], lags=lags, hln=False)

    assert result.stat == pytest.approx(expected_stat, abs=1e-4)


def test_swap_symmetry():
    """Verify sign reversal and symmetric p-values when A and B are swapped."""
    a = [1.0, 4.0, 2.0, 5.0, 3.0]
    b = [2.0, 3.0, 4.0, 4.0, 2.0]
    ab = dm_test(a, b, lags=1, hln=False)
    ba = dm_test(b, a, lags=1, hln=False)
    ab_less = dm_test(a, b, lags=1, hln=False, alternative="less")
    ba_greater = dm_test(b, a, lags=1, hln=False, alternative="greater")
    ab_greater = dm_test(a, b, lags=1, hln=False, alternative="greater")
    ba_less = dm_test(b, a, lags=1, hln=False, alternative="less")

    assert ba.stat == pytest.approx(-ab.stat, abs=1e-12)
    assert ba.mean_diff == pytest.approx(-ab.mean_diff, abs=1e-12)
    assert ba.p_value == pytest.approx(ab.p_value, abs=1e-12)
    assert ab_less.p_value == pytest.approx(ba_greater.p_value, abs=1e-12)
    assert ab_greater.p_value == pytest.approx(ba_less.p_value, abs=1e-12)


def test_lags_zero_matches_one_sample_t_statistic_with_requested_scaling():
    """Check that lag zero equals a one-sample t statistic scaled for 1/n variance."""
    differential = np.array([1.0, -2.0, 3.0, 0.5, 1.5])
    result = dm_test(differential, np.zeros_like(differential), lags=0, hln=False)
    expected = ttest_1samp(differential, 0).statistic * np.sqrt(
        len(differential) / (len(differential) - 1)
    )

    assert result.stat == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("lags", [0, 1, 2, 5, 10, 19])
def test_bartlett_long_run_variance_is_non_negative(lags):
    """Check that Bartlett HAC variance remains non-negative for random data."""
    rng = np.random.default_rng(42 + lags)
    differential = rng.normal(size=20)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = dm_test(differential, np.zeros_like(differential), lags=lags)

    assert np.isfinite(result.stat)


def test_scale_equivariance():
    """Check positive scaling preserves results except for the scaled mean."""
    a = np.array([1.0, 4.0, 2.0, 5.0, 3.0])
    b = np.array([2.0, 3.0, 4.0, 4.0, 2.0])
    original = dm_test(a, b, lags=1)
    scaled = dm_test(7.5 * a, 7.5 * b, lags=1)

    assert scaled.mean_diff == pytest.approx(7.5 * original.mean_diff, abs=1e-12)
    assert scaled.stat == pytest.approx(original.stat, abs=1e-12)
    assert scaled.p_value == pytest.approx(original.p_value, abs=1e-12)


def test_translation_invariance():
    """Check that a shared score shift leaves mean, statistic, and p-value unchanged."""
    a = np.array([1.0, 4.0, 2.0, 5.0, 3.0])
    b = np.array([2.0, 3.0, 4.0, 4.0, 2.0])
    original = dm_test(a, b, lags=1)
    shifted = dm_test(a + 100.0, b + 100.0, lags=1)

    assert shifted.mean_diff == pytest.approx(original.mean_diff, abs=1e-12)
    assert shifted.stat == pytest.approx(original.stat, abs=1e-12)
    assert shifted.p_value == pytest.approx(original.p_value, abs=1e-12)


def test_size_for_iid_normal_differentials():
    """Check the IID normal rejection rate stays near the nominal 5% level."""
    rng = np.random.default_rng(12345)
    rejections = 0

    for _ in range(2000):
        differential = rng.normal(size=200)
        rejections += dm_test(differential, np.zeros(200)).p_value < 0.05

    rejection_rate = rejections / 2000
    assert 0.03 <= rejection_rate <= 0.07


def test_hac_controls_ar1_size_better_than_zero_lags():
    """
    Compare lag-zero and HAC rejection rates under AR(1) dependence.

    Lag zero should over-reject, while the default HAC lag should stay below 10%
    and clearly below the lag-zero rate at the 5% level.
    """
    rng = np.random.default_rng(24680)
    naive_rejections = 0
    hac_rejections = 0

    for _ in range(1000):
        innovations = rng.normal(size=500)
        differential = np.empty(500)
        differential[0] = innovations[0]
        for index in range(1, len(differential)):
            differential[index] = 0.5 * differential[index - 1] + innovations[index]

        naive_rejections += dm_test(differential, np.zeros(500), lags=0).p_value < 0.05
        hac_rejections += dm_test(differential, np.zeros(500)).p_value < 0.05

    naive_rate = naive_rejections / 1000
    hac_rate = hac_rejections / 1000
    assert naive_rate > 0.15
    assert hac_rate < 0.10
    assert hac_rate < naive_rate


def test_power_for_positive_mean_differentials():
    """Check the test rejects positive mean alternatives at least 80% of the time."""
    rng = np.random.default_rng(98765)
    rejections = 0

    for _ in range(500):
        differential = rng.normal(loc=0.3, size=200)
        rejections += dm_test(differential, np.zeros(200)).p_value < 0.05

    assert rejections / 500 > 0.8


@pytest.mark.parametrize("differential", [[0, 0, 0], [4, 4, 4]])
def test_non_positive_variance_warns_and_returns_nan(differential):
    """Check constant differentials warn and return NaN instead of dividing by zero."""
    with pytest.warns(RuntimeWarning, match="long-run variance is non-positive"):
        result = dm_test(differential, np.zeros(3), lags=0)

    assert np.isnan(result.stat)
    assert np.isnan(result.p_value)


@pytest.mark.parametrize(
    ("scores_a", "scores_b", "message"),
    [
        ([[1, 2], [3, 4]], [[0, 0], [0, 0]], "scores_a must be 1-D"),
        ([1, 2, 3], [[0], [0], [0]], "scores_b must be 1-D"),
        ([1, 2, 3], [0, 0], "same length"),
        ([1, np.nan, 3], [0, 0, 0], "scores_a must contain only finite"),
        ([1, 2, 3], [0, np.inf, 0], "scores_b must contain only finite"),
        ([1, 2], [0, 0], "at least 3 observations"),
    ],
)
def test_invalid_scores_raise_value_error(scores_a, scores_b, message):
    """Check invalid score shapes, lengths, values, or size raise ValueError."""
    with pytest.raises(ValueError, match=message):
        dm_test(scores_a, scores_b)


@pytest.mark.parametrize("value", [0, -1, 1.0, True, np.bool_(False)])
def test_invalid_h_raises_value_error(value):
    """Check horizon values reject zero, negatives, floats, and booleans."""
    with pytest.raises(ValueError, match="h must be an integer"):
        dm_test([0, 1, 2], [1, 2, 3], h=value)


@pytest.mark.parametrize("value", [-1, 1.0, True, np.bool_(False)])
def test_invalid_explicit_lags_raise_value_error(value):
    """Check explicit lag values reject negatives, floats, and booleans."""
    with pytest.raises(ValueError, match="lags must be None or an integer"):
        dm_test([0, 1, 2], [1, 2, 3], lags=value)


def test_lags_at_least_n_raise_value_error():
    """Check an explicit lag equal to the sample size is rejected."""
    with pytest.raises(ValueError, match="lags must be less than"):
        dm_test([0, 1, 2], [1, 2, 3], lags=3)


@pytest.mark.parametrize(
    "alternative", ["equal", "LESS", None, ["less"], np.array(["less"])]
)
def test_invalid_alternative_raises_value_error(alternative):
    """Check unknown, non-string, and array-valued alternatives are rejected."""
    with pytest.raises(ValueError, match="alternative must be"):
        dm_test([0, 1, 2], [1, 2, 3], alternative=alternative)


def test_non_boolean_hln_raises_value_error():
    """Check hln accepts only boolean values."""
    with pytest.raises(ValueError, match="hln must be a bool"):
        dm_test([0, 1, 2], [1, 2, 3], hln=1)


def test_non_positive_hln_factor_argument_raises_value_error():
    """Check horizons that make the HLN factor non-positive raise ValueError."""
    with pytest.raises(ValueError, match="HLN correction factor must be positive"):
        dm_test([0, 1, 2], [1, 2, 3], h=3, hln=True)


def test_large_lag_count_warns():
    """Check lag counts above 20% of the sample size emit RuntimeWarning."""
    with pytest.warns(RuntimeWarning, match="lags / n exceeds 0.2"):
        dm_test([0, 1, 2, 3], [1, 1, 1, 1], lags=1, hln=False)


@pytest.mark.parametrize("n", [3, 4, 5, 20, 200])
def test_default_lags_are_capped_and_follow_bandwidth_rule(n):
    """Check default lags equal the capped h/n^(1/3) bandwidth rule."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = dm_test(np.arange(n), np.zeros(n), hln=False)
    expected = min(
        max(0, int(np.floor(0.75 * n ** (1.0 / 3.0)))),
        n - 1,
    )

    assert result.lags == expected
    assert result.lags <= n - 1


def test_default_lags_respect_h_minus_one_for_large_horizon():
    """Check a sufficiently large horizon raises default lags to h - 1."""
    result = dm_test(np.arange(20), np.zeros(20), h=5, hln=False)

    assert result.lags == 4


def test_array_lists_and_pandas_series_match():
    """Check lists, NumPy arrays, and pandas Series produce identical results."""
    pandas = pytest.importorskip("pandas")
    a = [1.0, 4.0, 2.0, 5.0, 3.0]
    b = [2.0, 3.0, 4.0, 4.0, 2.0]
    expected = dm_test(a, b, lags=1)

    for input_a, input_b in [
        (np.array(a), np.array(b)),
        (pandas.Series(a, index=list("abcde")), pandas.Series(b, index=list("edcba"))),
    ]:
        actual = dm_test(input_a, input_b, lags=1)
        assert actual == expected


def test_inputs_are_not_modified_and_integer_inputs_work():
    """Check integer arrays are supported and caller arrays remain unchanged."""
    a = np.array([4, 4, 4], dtype=np.int64)
    b = np.array([2, 7, 7], dtype=np.int64)
    original_a = a.copy()
    original_b = b.copy()

    result = dm_test(a, b, lags=0, hln=False)

    np.testing.assert_array_equal(a, original_a)
    np.testing.assert_array_equal(b, original_b)
    assert result.mean_diff == pytest.approx(-4 / 3, abs=1e-12)


def test_result_is_frozen():
    """Check DMResult is immutable and uses the exported dataclass type."""
    result = dm_test([1, 2, 4], [2, 2, 3], lags=0)

    assert isinstance(result, DMResult)
    with pytest.raises(AttributeError):
        result.stat = 0.0


def test_p_value_uses_normal_distribution_without_hln():
    """Check no-HLN p-values use the two-sided standard-normal reference."""
    result = dm_test([1, 2, 4], [2, 2, 3], lags=0, hln=False)

    assert result.p_value == pytest.approx(2 * norm.sf(abs(result.stat)), abs=1e-12)

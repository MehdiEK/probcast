import numpy as np
import pytest

from probcast.diagnostics import average_interval_width, interval_coverage
from probcast.metrics import mean_winkler_score


class TestIntervalCoverage:
    @pytest.mark.parametrize(
        ("y_true", "lower", "upper", "expected"),
        [
            ([0.5, 0.6], [0, 0], [1, 1], 1.0),  # 2 covered / 2 total
            ([-1, 2], [0, 0], [1, 1], 0.0),  # 0 covered / 2 total
            ([0.5, -1, 3, 0.5], [0, 0, 0, 0], [1, 1, 1, 1], 0.5),  # 2 / 4
            ([0, 1], [0, 0], [1, 1], 1.0),  # Both closed-interval boundaries count.
            ([1, 2, 3, 4, 5], [0, 3, 2, 4, 6], [2, 4, 4, 4, 8], 0.6),  # 3 / 5
            ([2, 3, 4], [2, 2, 2], [2, 2, 2], 1.0 / 3.0),  # 1 match / 3 total
        ],
    )
    def test_known_values(self, y_true, lower, upper, expected):
        """Compute closed-interval coverage for representative cases."""
        assert interval_coverage(y_true, lower, upper) == pytest.approx(expected)

    def test_mixed_example_arithmetic(self):
        """Count three covered observations out of five."""
        # 1 in [0,2], 3 in [2,4], and 4 in [4,4] are covered: 3/5 = 0.6.
        assert interval_coverage(
            [1, 2, 3, 4, 5], [0, 3, 2, 4, 6], [2, 4, 4, 4, 8]
        ) == pytest.approx(0.6)

    @pytest.mark.parametrize(
        ("y_true", "expected"),
        [([1], 1.0), ([2], 0.0)],
    )
    def test_single_observation(self, y_true, expected):
        """Handle a single covered or uncovered observation."""
        assert interval_coverage(y_true, [0], [1]) == expected

    def test_coverage_bounds_and_count(self):
        """Coverage is a fraction whose product by n is an integer."""
        coverage = interval_coverage([0, 1, 2, 3], [0, 1, 2, 4], [0, 1, 3, 5])

        assert 0.0 <= coverage <= 1.0
        assert coverage * 4 == pytest.approx(round(coverage * 4))

    def test_common_shift_and_positive_scaling_invariance(self):
        """Preserve coverage under shifts and positive scale changes."""
        original = interval_coverage([0, 3], [1, 1], [2, 4])
        shifted = interval_coverage([10, 13], [11, 11], [12, 14])
        scaled = interval_coverage([0, 15], [5, 5], [10, 20])

        assert shifted == original
        assert scaled == original

    def test_widening_intervals_never_decreases_coverage(self):
        """Count at least as many observations after widening intervals."""
        original = interval_coverage([-1, 0, 2, 4], [0, 1, 1, 2], [1, 2, 3, 3])
        widened = interval_coverage([-1, 0, 2, 4], [-1, 0, 0, 1], [2, 3, 4, 4])

        assert widened >= original

    @pytest.mark.parametrize(
        "inputs",
        [
            ([0, 2], [-1, 1], [1, 3]),
            ((0, 2), (-1, 1), (1, 3)),
            (np.array([0, 2]), np.array([-1, 1]), np.array([1, 3])),
        ],
    )
    def test_common_array_likes(self, inputs):
        """Accept lists, tuples, and NumPy arrays identically."""
        assert interval_coverage(*inputs) == 1.0

    def test_pandas_series(self):
        """Accept pandas Series when installed in the test environment."""
        pandas = pytest.importorskip("pandas")

        assert (
            interval_coverage(
                pandas.Series([0, 2]), pandas.Series([-1, 1]), pandas.Series([1, 3])
            )
            == 1.0
        )

    def test_integer_and_float_inputs_match(self):
        """Convert integer inputs consistently with equivalent floats."""
        assert interval_coverage([0, 3], [1, 1], [2, 4]) == interval_coverage(
            [0.0, 3.0], [1.0, 1.0], [2.0, 4.0]
        )

    def test_supports_nd_arrays(self):
        """Average coverage over all elements in N-dimensional inputs."""
        assert interval_coverage([[0, 2]], [[-1, 1]], [[1, 3]]) == 1.0

    def test_handles_large_values(self):
        """Keep valid large magnitudes finite."""
        assert interval_coverage([1e300], [0.0], [2e300]) == 1.0

    @pytest.mark.parametrize(
        ("y_true", "lower", "upper", "error", "message"),
        [
            ([0, 1], [0, 2], [1, 1], ValueError, "lower must be less than or equal"),
            ([0, 1], [0], [1, 2], ValueError, "identical shapes"),
            ([], [], [], ValueError, "must not be empty"),
            ([np.nan], [0], [1], ValueError, "y_true must contain only finite"),
            ([0], [np.inf], [1], ValueError, "lower must contain only finite"),
            ([0], [0], [-np.inf], ValueError, "upper must contain only finite"),
        ],
    )
    def test_validation_errors_propagate(self, y_true, lower, upper, error, message):
        """Propagate array validation errors with their original messages."""
        with pytest.raises(error, match=message):
            interval_coverage(y_true, lower, upper)


class TestAverageWidth:
    @pytest.mark.parametrize(
        ("lower", "upper", "expected"),
        [
            ([0, 0, 0], [2, 2, 2], 2.0),  # (2 + 2 + 2) / 3 = 2
            ([0, 1], [0, 1], 0.0),  # (0 + 0) / 2 = 0
            ([0, 3, 2, 4, 6], [2, 4, 4, 4, 8], 1.4),  # 7 / 5
        ],
    )
    def test_known_values(self, lower, upper, expected):
        """Compute the mean distance between interval bounds."""
        assert average_interval_width(lower, upper) == pytest.approx(expected)

    def test_mixed_example_arithmetic(self):
        """Average widths 2, 1, 2, 0, and 2 to get 7/5 = 1.4."""
        assert average_interval_width(
            [0, 3, 2, 4, 6], [2, 4, 4, 4, 8]
        ) == pytest.approx(1.4)

    def test_width_is_non_negative(self):
        """Return a non-negative width for valid interval bounds."""
        assert average_interval_width([0, 1], [2, 1]) >= 0.0

    def test_common_shift_and_positive_scaling(self):
        """Preserve widths under shifts and scale them by positive constants."""
        original = average_interval_width([1, 1], [2, 4])
        shifted = average_interval_width([11, 11], [12, 14])
        scaled = average_interval_width([5, 5], [10, 20])

        assert shifted == pytest.approx(original)
        assert scaled == pytest.approx(5.0 * original)

    def test_widening_intervals_never_decreases_width(self):
        """Increase or preserve mean width after widening intervals."""
        original = average_interval_width([0, 1], [1, 2])
        widened = average_interval_width([-1, 0], [2, 3])

        assert widened >= original

    def test_winkler_score_agrees_with_width_and_coverage(self):
        """Winkler score equals width only when all observations are covered."""
        all_covered = ([1, 2], [0, 1], [3, 4])
        with_miss = ([-1, 2], [0, 1], [3, 4])

        score = mean_winkler_score(*all_covered, alpha=0.1)
        assert score == pytest.approx(
            average_interval_width(all_covered[1], all_covered[2])
        )
        assert interval_coverage(*all_covered) == 1.0

        score = mean_winkler_score(*with_miss, alpha=0.1)
        assert score >= average_interval_width(with_miss[1], with_miss[2])
        assert interval_coverage(*with_miss) < 1.0

    @pytest.mark.parametrize(
        "inputs",
        [
            ([-1, 1], [1, 3]),
            ((-1, 1), (1, 3)),
            (np.array([-1, 1]), np.array([1, 3])),
        ],
    )
    def test_common_array_likes(self, inputs):
        """Accept lists, tuples, and NumPy arrays identically."""
        assert average_interval_width(*inputs) == 2.0

    def test_pandas_series(self):
        """Accept pandas Series when installed in the test environment."""
        pandas = pytest.importorskip("pandas")

        assert (
            average_interval_width(pandas.Series([-1, 1]), pandas.Series([1, 3])) == 2.0
        )

    def test_integer_and_float_inputs_match(self):
        """Convert integer inputs consistently with equivalent floats."""
        assert average_interval_width([1, 1], [2, 4]) == average_interval_width(
            [1.0, 1.0], [2.0, 4.0]
        )

    def test_supports_nd_arrays(self):
        """Average widths across all elements in N-dimensional inputs."""
        assert average_interval_width([[-1, 1]], [[1, 3]]) == 2.0

    def test_handles_large_values_without_overflow(self):
        """Compute finite widths at large but representable magnitudes."""
        assert average_interval_width([0.0, 0.0], [1e300, 1e300]) == 1e300

    def test_unrepresentable_width_raises_overflow_error(self):
        """Report when subtracting finite bounds would overflow float64."""
        with pytest.raises(OverflowError, match="not representable as a finite float"):
            average_interval_width([-1.7e308], [1.7e308])

    @pytest.mark.parametrize(
        ("lower", "upper", "error", "message"),
        [
            ([0, 2], [1, 1], ValueError, "lower must be less than or equal"),
            ([0], [1, 2], ValueError, "identical shapes"),
            ([], [], ValueError, "must not be empty"),
            ([np.inf], [1], ValueError, "lower must contain only finite"),
            ([0], [-np.inf], ValueError, "upper must contain only finite"),
        ],
    )
    def test_validation_errors_propagate(self, lower, upper, error, message):
        """Propagate array validation errors with their original messages."""
        with pytest.raises(error, match=message):
            average_interval_width(lower, upper)

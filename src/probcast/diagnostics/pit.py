from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray

from probcast._validation import check_pit_inputs

if TYPE_CHECKING:
    import pandas as pd


@dataclass(frozen=True)
class PitHistogram:
    """Numerical summary of a probability integral transform histogram."""

    counts: NDArray[np.int64]
    density: NDArray[np.float64]
    bin_edges: NDArray[np.float64]
    n_obs: int
    expected_count: float

    def to_frame(self) -> pd.DataFrame:
        """Return histogram bins as a pandas DataFrame.

        Pandas is imported only when this method is called.
        """
        import pandas as pd

        return pd.DataFrame(
            {
                "bin_left": self.bin_edges[:-1],
                "bin_right": self.bin_edges[1:],
                "counts": self.counts,
                "density": self.density,
                "expected_count": self.expected_count,
            }
        )


def pit_values(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    quantile_levels: ArrayLike,
    *,
    tails: str = "uniform",
    random_state: int | np.random.Generator | None = None,
    sort_quantiles: bool = False,
) -> NDArray[np.float64]:
    """Compute randomized PIT values from quantile forecasts.

    Between distinct adjacent forecast quantiles, the CDF is assumed to vary
    linearly. Equal adjacent forecasts represent a point mass; observations at
    that value receive a uniform PIT draw over the corresponding quantile-level
    interval. Outside the forecast range, ``tails="uniform"`` assumes uniform
    CDF mass across the unresolved tail interval, while ``tails="clip"``
    assigns the nearest forecast level deterministically.

    :param y_true: Array-like of shape (n,)
        Observed values.
    :param y_pred: Array-like of shape (n, q)
        Forecast quantiles, non-decreasing across each row unless
        ``sort_quantiles=True``.
    :param quantile_levels: Array-like of shape (q,)
        Strictly increasing quantile levels in (0, 1).
    :param tails: {"uniform", "clip"}, default="uniform"
        How to assign PIT values outside the forecast quantile range.
    :param random_state: int or numpy.random.Generator, optional
        Seed or generator for randomized PIT values.
    :param sort_quantiles: bool, default=False
        Sort each row of forecast values instead of rejecting crossings.

    :return NDArray[np.float64]:
        One PIT value in [0, 1] for each observation.

    :raises ValueError:
        If inputs are malformed or non-finite, forecast quantiles cross,
        or ``tails`` is not supported.

    Examples
    --------
    >>> pit_values([0.5], [[0, 1]], [0.25, 0.75])
    array([0.5])
    """
    if tails not in ("uniform", "clip"):
        raise ValueError("tails must be either 'uniform' or 'clip'")

    # Validate shapes, finite values, increasing levels, and row ordering first.
    y, q_pred, taus = check_pit_inputs(
        y_true, y_pred, quantile_levels, sort_quantiles=sort_quantiles
    )
    rng = np.random.default_rng(random_state)
    n, n_quantiles = q_pred.shape
    values = np.empty(n, dtype=float)

    # Handle exact hits before looking for intervals. A single hit maps to its
    # level; a run of equal forecasts represents a point mass and gets a draw
    # across the full probability interval covered by that run.
    equal = y[:, None] == q_pred
    has_equal = equal.any(axis=1)
    if has_equal.any():
        first_equal = np.argmax(equal, axis=1)
        last_equal = n_quantiles - 1 - np.argmax(equal[:, ::-1], axis=1)
        flat = has_equal & (first_equal != last_equal)
        point = has_equal & ~flat
        values[point] = taus[first_equal[point]]
        values[flat] = rng.uniform(
            taus[first_equal[flat]], taus[last_equal[flat]]
        )

    # Count forecasts strictly below each observation. This gives its
    # insertion point in the sorted quantile row without looping over samples.
    insertion = np.count_nonzero(y[:, None] > q_pred, axis=1)
    below = ~has_equal & (insertion == 0)
    above = ~has_equal & (insertion == n_quantiles)
    between = ~has_equal & (insertion > 0) & (insertion < n_quantiles)

    # The forecast grid does not specify tail CDF shape, so either randomize
    # over the unresolved probability interval or clip to its endpoint.
    if below.any():
        values[below] = (
            rng.uniform(0.0, taus[0], size=np.count_nonzero(below))
            if tails == "uniform"
            else taus[0]
        )
    if above.any():
        values[above] = (
            rng.uniform(taus[-1], 1.0, size=np.count_nonzero(above))
            if tails == "uniform"
            else taus[-1]
        )

    # Interpolate CDF probability linearly between the bracketing quantiles.
    if between.any():
        rows = np.flatnonzero(between)
        right = insertion[rows]
        left = right - 1
        values[rows] = taus[left] + (y[rows] - q_pred[rows, left]) * (
            (taus[right] - taus[left])
            / (q_pred[rows, right] - q_pred[rows, left])
        )

    return values


def pit_histogram(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    quantile_levels: ArrayLike,
    *,
    n_bins: int = 10,
    tails: str = "uniform",
    random_state: int | np.random.Generator | None = None,
    sort_quantiles: bool = False,
) -> PitHistogram:
    """Compute a normalized PIT histogram without plotting.

    PIT interpolation assumes a linear CDF between distinct forecast
    quantiles. Equal adjacent forecasts represent a point mass. In the tails,
    ``tails="uniform"`` spreads values uniformly across the unresolved tail
    interval; ``tails="clip"`` clips to the nearest supplied quantile level.
    When the number of bins exceeds the number of quantile intervals, the
    resulting histogram may show detail the forecast grid cannot resolve.

    :param y_true: Array-like of shape (n,)
        Observed values.
    :param y_pred: Array-like of shape (n, q)
        Forecast quantiles, non-decreasing across each row unless
        ``sort_quantiles=True``.
    :param quantile_levels: Array-like of shape (q,)
        Strictly increasing quantile levels in (0, 1).
    :param n_bins: int, default=10
        Number of equal-width bins spanning [0, 1].
    :param tails: {"uniform", "clip"}, default="uniform"
        How to assign PIT values outside the forecast quantile range.
    :param random_state: int or numpy.random.Generator, optional
        Seed or generator for randomized PIT values.
    :param sort_quantiles: bool, default=False
        Sort each row of forecast values instead of rejecting crossings.

    :return PitHistogram:
        Bin counts, normalized densities (uniform density is 1.0), bin edges,
        observation count, and expected count per bin.

    :raises ValueError:
        If inputs are malformed, ``n_bins`` is not a positive integer,
        forecast quantiles cross, or ``tails`` is not supported.

    Examples
    --------
    >>> result = pit_histogram([0.5], [[0, 1]], [0.25, 0.75], n_bins=2)
    >>> result.density
    array([0., 2.])
    """
    if isinstance(n_bins, (bool, np.bool_)) or not isinstance(
        n_bins, (int, np.integer)
    ):
        raise ValueError("n_bins must be a positive integer")
    if n_bins <= 0:
        raise ValueError("n_bins must be a positive integer")

    y, _, taus = check_pit_inputs(
        y_true, y_pred, quantile_levels, sort_quantiles=sort_quantiles
    )
    values = pit_values(
        y,
        y_pred,
        taus,
        tails=tails,
        random_state=random_state,
        sort_quantiles=sort_quantiles,
    )
    if n_bins > taus.size + 1:
        warnings.warn(
            "n_bins exceeds the number of quantile intervals (q + 1); "
            "the PIT histogram cannot resolve structure finer than the "
            "quantile grid",
            UserWarning,
            stacklevel=2,
        )

    counts, bin_edges = np.histogram(values, bins=n_bins, range=(0.0, 1.0))
    density = counts.astype(float) * n_bins / values.size

    return PitHistogram(
        counts=counts,
        density=density,
        bin_edges=bin_edges,
        n_obs=int(values.size),
        expected_count=float(values.size / n_bins),
    )

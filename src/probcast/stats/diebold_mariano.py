from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from scipy.stats import norm, t

from probcast._validation import check_dm_test_inputs


@dataclass(frozen=True)
class DMResult:
    """Result of a Diebold-Mariano comparison of two forecasting methods."""

    stat: float
    p_value: float
    mean_diff: float
    lags: int
    n: int
    alternative: str
    hln: bool


def dm_test(
    scores_a: ArrayLike,
    scores_b: ArrayLike,
    h: int = 1,
    lags: int | None = None,
    alternative: str = "two-sided",
    hln: bool = True,
) -> DMResult:
    """
    Compare the expected losses of two forecasting methods with a DM test.

    The null hypothesis is equal expected loss, ``E[d_t] = 0``, where
    ``d_t = scores_a[t] - scores_b[t]``. The loss differential is estimated
    using its sample mean and a Bartlett-weighted HAC variance with 1/n
    autocovariance normalisation:

    ``gamma_k = sum((d_t - mean(d)) * (d_{t-k} - mean(d))) / n``

    ``V = gamma_0 + 2 * sum((1 - k / (lags + 1)) * gamma_k)`` for ``k`` from
    1 through ``lags``. The statistic is ``mean(d) / sqrt(V / n)``.

    By default, ``lags`` is the smaller of ``n - 1`` and the larger of
    ``h - 1`` and ``floor(0.75 * n**(1/3))``. The ``h - 1`` rule holds under
    efficient forecasts; the ``n**(1/3)`` rule balances bias and variance in
    estimating the long-run variance. An explicit ``lags`` value is used as
    supplied.

    If ``hln=True``, the statistic is multiplied by the
    Harvey-Leybourne-Newbold factor
    ``sqrt((n + 1 - 2*h + h*(h - 1)/n) / n)`` and compared with a Student-t
    distribution with ``n - 1`` degrees of freedom. Otherwise, the unadjusted
    statistic is compared with a standard normal distribution.

    A negative ``mean_diff`` and a negative statistic mean that A has the
    lower (better) average score. ``alternative="less"`` tests that A is
    better (``E[d_t] < 0``); ``"greater"`` tests that B is better.

    :param scores_a: ArrayLike
        One-dimensional per-observation losses from method A.
    :param scores_b: ArrayLike
        One-dimensional, aligned per-observation losses from method B.
        Alignment is the caller's responsibility; indexes are not used.
    :param h: int, default=1
        Forecast horizon, an integer greater than or equal to one.
    :param lags: int or None, default=None
        Non-negative HAC truncation lag, or ``None`` for the default rule.
    :param alternative: {"two-sided", "less", "greater"}, default="two-sided"
        Alternative hypothesis used to calculate the p-value.
    :param hln: bool, default=True
        Whether to apply the Harvey-Leybourne-Newbold small-sample correction.

    :return: DMResult
        Test statistic, p-value, mean loss differential, lag count, sample
        size, alternative, and whether the HLN correction was applied.

    :raises TypeError: If a score array cannot be converted to float.
    :raises ValueError: If inputs have invalid dimensions, lengths, values,
        or options, or if the HLN correction factor is non-positive.

    :raises RuntimeWarning: If the long-run variance is non-positive or the
        chosen lag count exceeds 20% of the sample size.

    Assumptions
    -----------
    The loss differential is stationary and weakly dependent. Forecasts are
    treated as given: the test compares forecasting procedures as run, not
    models in the abstract. Inputs are not aligned by index, and non-finite
    values are rejected rather than dropped.

    Limitations
    -----------
    This minimal test does not provide seasonality handling or daily
    aggregation, multivariate DM, conditional predictive ability
    (Giacomini-White), block bootstrap or single-model confidence intervals,
    multiple-comparison corrections, automatic bandwidth selection, or
    fixed-b critical values. It includes no metric-specific wrapper.

    Do not use this minimal implementation for strongly seasonal data,
    heavy-tailed losses, or many pairwise comparisons without addressing
    those properties separately.

    Examples
    --------
    >>> result = dm_test([1.0, 2.0, 1.5], [1.5, 2.5, 2.0], lags=0)
    >>> result.mean_diff
    -0.5
    """
    # Check validity of the inputs 
    a, b, h_value, lags_value, alternative_value, hln_value = check_dm_test_inputs(
        scores_a, scores_b, h, lags, alternative, hln
    )

    # Compute the loss differential and its mean
    n = a.size
    differential = a - b
    if not np.isfinite(differential).all():
        raise ValueError(
            "the loss differential must be representable as finite float64"
        )
    mean_diff = float(np.mean(differential))

    # Determine the number of lags to use in the long-run variance estimate
    if lags_value is None:
        automatic_lags = int(np.floor(0.75 * n ** (1.0 / 3.0)))
        lags_value = min(max(h_value - 1, automatic_lags), n - 1)

    if lags_value / n > 0.2:
        warnings.warn(
            "lags / n exceeds 0.2; the long-run variance estimate may be unreliable",
            RuntimeWarning,
            stacklevel=2,
        )

    # Compute the Bartlett-weighted long-run variance estimate
    centered = differential - mean_diff
    variance = float(np.dot(centered, centered) / n)
    for lag in range(1, lags_value + 1):
        autocovariance = float(np.dot(centered[lag:], centered[:-lag]) / n)
        weight = 1.0 - lag / (lags_value + 1)
        variance += 2.0 * weight * autocovariance

    if variance <= 0.0:
        warnings.warn(
            "the long-run variance is non-positive; "
            "returning nan statistic and p-value",
            RuntimeWarning,
            stacklevel=2,
        )
        statistic = float("nan")
        p_value = float("nan")
    else:
        statistic = mean_diff / np.sqrt(variance / n)
        if hln_value:
            factor_argument = n + 1 - 2 * h_value + h_value * (h_value - 1) / n
            statistic *= np.sqrt(factor_argument / n)
            distribution = t(df=n - 1)
        else:
            distribution = norm

        if alternative_value == "two-sided":
            p_value = float(2.0 * distribution.sf(abs(statistic)))
        elif alternative_value == "less":
            p_value = float(distribution.cdf(statistic))
        else:
            p_value = float(distribution.sf(statistic))

    return DMResult(
        stat=float(statistic),
        p_value=float(p_value),
        mean_diff=mean_diff,
        lags=lags_value,
        n=n,
        alternative=alternative_value,
        hln=hln_value,
    )

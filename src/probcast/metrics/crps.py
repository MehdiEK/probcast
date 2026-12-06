from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from probcast._validation import check_crps_ensemble_inputs, check_quantile_inputs
from probcast.metrics.quantile import pinball_loss


def crps_ensemble(
    y: ArrayLike, ens: ArrayLike, fair: bool = False
) -> float | NDArray[np.float64]:
    """Compute the continuous ranked probability score for an ensemble.

    The CRPS is computed independently for every observation using the
    ensemble's last axis as its member axis. The biased empirical estimator is
    used by default; setting ``fair=True`` applies the fair estimator.
    NaN values propagate to the score for the affected observation. Infinite
    values are rejected.

    :param y: ArrayLike
        Observed values, with any shape (including a scalar).
    :param ens: ArrayLike
        Ensemble members, shaped ``(..., m)`` with leading dimensions matching
        ``y``.
    :param fair: bool, default=False
        If True, use the fair estimator. It requires at least two members.

    :return: CRPS as a float for a scalar observation, otherwise an array with
        the same shape as ``y``. Lower scores are better.

    :raises TypeError: If an input cannot be converted to a float array or
        ``fair`` is not a bool.
    :raises ValueError: If shapes do not match, there are no ensemble members,
        infinite values are present, or the fair estimator has only one member.

    Examples
    --------
    >>> crps_ensemble(0, [0, 2])
    0.5
    >>> crps_ensemble(0, [0, 2], fair=True)
    0.0

    See Also
    --------
    crps_from_quantiles : Approximate CRPS from quantile forecasts.
    """
    y_values, members = check_crps_ensemble_inputs(y, ens, fair)
    member_count = members.shape[-1]
    sorted_members = np.sort(members, axis=-1)

    ranks = np.arange(1, member_count + 1, dtype=np.float64)
    coefficients = 2.0 * ranks - member_count - 1.0
    pairwise_sum_half = np.sum(sorted_members * coefficients, axis=-1)
    denominator = member_count * (member_count - 1) if fair else member_count**2
    with np.errstate(invalid="ignore"):
        scores = np.mean(np.abs(members - y_values[..., None]), axis=-1)
        scores -= pairwise_sum_half / denominator

    if y_values.ndim == 0:
        return float(scores)
    return scores


def crps_from_quantiles(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    quantile_levels: ArrayLike,
    *,
    tails: Literal["extend", "truncate"] = "extend",
    sort_quantiles: bool = False,
    reduction: Literal["mean", "none"] = "mean",
) -> float | NDArray[np.float64]:
    """Approximate CRPS by integrating pinball losses over quantile levels.

    The approximation uses the trapezoidal rule on the supplied quantile grid.
    With ``tails="extend"``, the first and last forecasts are held constant
    outside the grid and the resulting tail segments are integrated as well.
    For a single quantile, this extension integrates to the absolute error
    ``abs(y_true - y_pred)``; it is not simply twice the pinball loss at that
    one level. With ``tails="truncate"``, only the interval between the
    outermost supplied levels is integrated, without rescaling. This
    underestimates CRPS and is comparable only between forecasts using the
    same levels.

    Approximation error depends on the density of the quantile grid,
    especially in the tails. Scores computed with different quantile grids are
    not strictly comparable. The score is in the units of ``y_true``.

    :param y_true: array-like of shape (n,)
        Observed values.
    :param y_pred: array-like of shape (n, q)
        Forecast values for each quantile level.
    :param quantile_levels: array-like of shape (q,)
        Strictly increasing quantile levels in (0, 1).
    :param tails: {"extend", "truncate"}, default="extend"
        Extend the outermost forecasts to levels zero and one, or integrate
        only between the supplied levels.
    :param sort_quantiles: bool, default=False
        Raise if forecasts cross between adjacent levels. If True, sort each
        row of forecasts before integrating.
    :param reduction: {"mean", "none"}, default="mean"
        Return the mean score across observations, or one score per
        observation.

    :return: A Python float for ``reduction="mean"``, otherwise an array of
        shape ``(n,)``.

    :raises TypeError: If ``sort_quantiles`` is not a bool.
    :raises ValueError: If the input shapes or levels are invalid, forecasts
        cross and sorting is disabled, or an option has an unsupported value.

    See Also
    --------
    crps_ensemble : Compute CRPS from ensemble samples.
    pinball_loss : Compute pinball loss at individual quantile levels.

    Examples
    --------
    >>> crps_from_quantiles([1], [[0]], [0.5])
    1.0
    """
    y, predictions, levels = check_quantile_inputs(y_true, y_pred, quantile_levels)

    if not isinstance(sort_quantiles, (bool, np.bool_)):
        raise TypeError(f"sort_quantiles must be a bool; got {sort_quantiles!r}")
    if tails not in ("extend", "truncate"):
        raise ValueError("tails must be either 'extend' or 'truncate'")
    if reduction not in ("mean", "none"):
        raise ValueError("reduction must be either 'mean' or 'none'")

    if sort_quantiles:
        predictions = np.sort(predictions, axis=1)
    elif np.any(np.diff(predictions, axis=1) < 0.0):
        raise ValueError(
            "quantile forecasts must be nondecreasing across levels; "
            "set sort_quantiles=True to sort each row"
        )

    losses = np.asarray(
        pinball_loss(y, predictions, levels, reduction="none"),
        dtype=np.float64,
    )
    if tails == "extend":
        # check_quantile_inputs requires levels in (0, 1), so evaluate the
        # exact endpoint losses directly for the constant-forecast tails.
        left_loss = np.maximum(predictions[:, 0] - y, 0.0)
        right_loss = np.maximum(y - predictions[:, -1], 0.0)
        losses = np.concatenate(
            (left_loss[:, None], losses, right_loss[:, None]), axis=1
        )
        integration_levels = np.concatenate(([0.0], levels, [1.0]))
    else:
        integration_levels = levels

    scores = 2.0 * np.trapezoid(losses, x=integration_levels, axis=1)
    if reduction == "none":
        return scores
    return float(scores.mean())

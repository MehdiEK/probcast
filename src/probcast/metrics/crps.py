import numpy as np
from numpy.typing import ArrayLike, NDArray

from probcast._validation import check_crps_ensemble_inputs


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
    """
    y_values, members = check_crps_ensemble_inputs(y, ens, fair)
    member_count = members.shape[-1]
    sorted_members = np.sort(members, axis=-1)

    ranks = np.arange(1, member_count + 1, dtype=np.float64)
    coefficients = 2.0 * ranks - member_count - 1.0
    pairwise_sum_half = np.sum(sorted_members * coefficients, axis=-1)
    denominator = (
        member_count * (member_count - 1) if fair else member_count**2
    )
    with np.errstate(invalid="ignore"):
        scores = np.mean(np.abs(members - y_values[..., None]), axis=-1)
        scores -= pairwise_sum_half / denominator

    if y_values.ndim == 0:
        return float(scores)
    return scores
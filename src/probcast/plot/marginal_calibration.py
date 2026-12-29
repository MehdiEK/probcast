from __future__ import annotations

from typing import TYPE_CHECKING, Any

from probcast.diagnostics import MarginalCalibrationResult
from probcast.plot._compat import plt

if TYPE_CHECKING:
    from matplotlib.axes import Axes


def plot_marginal_calibration(
    result: MarginalCalibrationResult,
    *,
    ax: Axes | None = None,
    show: bool = False,
    title: str | None = None,
    **line_kwargs: Any,
) -> Axes:
    """Plot the marginal calibration difference against its thresholds.

    :param result: MarginalCalibrationResult
        Precomputed marginal calibration curves.
    :param ax: matplotlib.axes.Axes, optional
        Axes to draw on. A new figure and axes are created when omitted.
    :param show: bool, default=False
        Call ``matplotlib.pyplot.show`` after drawing when True.
    :param title: str, optional
        Title to set on the axes.
    :param line_kwargs: Any
        Keyword arguments forwarded to ``Axes.plot`` for the difference curve.

    :return: matplotlib.axes.Axes
        The axes containing the plot.

    :raises TypeError: If ``result`` is not a ``MarginalCalibrationResult``.

    Examples
    --------
    >>> result = marginal_calibration_from_samples([0, 1], [[0], [1]])
    >>> ax = plot_marginal_calibration(result)
    """
    if not isinstance(result, MarginalCalibrationResult):
        raise TypeError(
            f"result must be a MarginalCalibrationResult; got {type(result).__name__}"
        )

    if ax is None:
        _, ax = plt.subplots()

    ax.plot(result.thresholds, result.difference, **line_kwargs)
    ax.axhline(0.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Forecast CDF - Observed CDF")
    if title is not None:
        ax.set_title(title)
    if show:
        plt.show()

    return ax

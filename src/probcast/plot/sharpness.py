from __future__ import annotations

from typing import TYPE_CHECKING, Any

from probcast.diagnostics import SharpnessResult
from probcast.plot._compat import plt

if TYPE_CHECKING:
    from matplotlib.axes import Axes


def plot_sharpness(
    result: SharpnessResult,
    *,
    ax: Axes | None = None,
    show: bool = False,
    title: str | None = None,
    **box_kwargs: Any,
) -> Axes:
    """Plot the distribution of central prediction interval widths.

    :param result: SharpnessResult
        Precomputed interval widths for each time and central level.
    :param ax: matplotlib.axes.Axes, optional
        Axes to draw on. A new figure and axes are created when omitted.
    :param show: bool, default=False
        Call ``matplotlib.pyplot.show`` after drawing when True.
    :param title: str, optional
        Title to set on the axes.
    :param box_kwargs: Any
        Keyword arguments forwarded to ``Axes.boxplot``.

    :return: matplotlib.axes.Axes
        The axes containing the plot.

    :raises TypeError: If ``result`` is not a ``SharpnessResult``.

    Examples
    --------
    >>> result = sharpness_from_samples([[0, 1, 2, 3]])
    >>> ax = plot_sharpness(result)
    """
    if not isinstance(result, SharpnessResult):
        raise TypeError(
            f"result must be a SharpnessResult; got {type(result).__name__}"
        )

    if ax is None:
        _, ax = plt.subplots()

    level_labels = [f"{100.0 * level:g}%" for level in result.levels]
    ax.boxplot(result.widths, tick_labels=level_labels, showmeans=True, **box_kwargs)
    ax.set_xlabel("Central interval level")
    ax.set_ylabel("Interval width")
    if title is not None:
        ax.set_title(title)
    if show:
        plt.show()

    return ax

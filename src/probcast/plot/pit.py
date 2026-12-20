from __future__ import annotations

from typing import TYPE_CHECKING, Any

from probcast.diagnostics import PitHistogram
from probcast.plot._compat import plt

if TYPE_CHECKING:
    from matplotlib.axes import Axes


def plot_pit_histogram(
    pit: PitHistogram,
    *,
    ax: Axes | None = None,
    show: bool = False,
    title: str | None = None,
    show_reference: bool = True,
    **hist_kwargs: Any,
) -> Axes:
    """Plot a normalized histogram of probability integral transform values.

    :param pit: PitHistogram
        Precomputed PIT histogram containing bin edges and normalized density.
    :param ax: matplotlib.axes.Axes, optional
        Axes to draw on. A new figure and axes are created when omitted.
    :param show: bool, default=False
        Call ``matplotlib.pyplot.show`` after drawing when True.
    :param title: str, optional
        Title to set on the axes.
    :param show_reference: bool, default=True
        Draw the dashed uniform-density reference line when True.
    :param hist_kwargs: Any
        Keyword arguments forwarded to ``Axes.bar`` for the histogram bars.

    :return: matplotlib.axes.Axes
        The axes containing the histogram.

    :raises TypeError: If ``pit`` is not a ``PitHistogram``.

    Examples
    --------
    >>> from probcast.diagnostics import pit_histogram
    >>> result = pit_histogram([0.0], [[0.0, 1.0]], [0.25, 0.75])
    >>> ax = plot_pit_histogram(result)
    >>> import matplotlib.pyplot as plt
    >>> fig, axes = plt.subplots(1, 2)
    >>> plot_pit_histogram(result, ax=axes[0])
    """
    if not isinstance(pit, PitHistogram):
        raise TypeError(f"pit must be a PitHistogram; got {type(pit).__name__}")

    if ax is None:
        _, ax = plt.subplots()

    widths = pit.bin_edges[1:] - pit.bin_edges[:-1]
    ax.bar(
        pit.bin_edges[:-1],
        pit.density,
        width=widths,
        align="edge",
        **hist_kwargs,
    )
    if show_reference:
        ax.axhline(1.0, color="black", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.set_xlabel("PIT value")
    ax.set_ylabel("Density")
    ax.set_xlim(0.0, 1.0)
    if title is not None:
        ax.set_title(title)
    if show:
        plt.show()

    return ax

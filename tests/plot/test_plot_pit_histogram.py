"""Tests for the optional PIT histogram plot."""

import pytest

pytest.importorskip("matplotlib")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from probcast.diagnostics import pit_histogram
from probcast.plot import plot_pit_histogram


@pytest.fixture
def calibrated_pit():
    rng = np.random.default_rng(2026)
    y_true = rng.uniform(0.0, 1.0, size=100)
    y_pred = np.broadcast_to(np.array([[0.0, 1.0]]), (y_true.size, 2))
    return pit_histogram(
        y_true,
        y_pred,
        [0.01, 0.99],
        n_bins=3,
        tails="uniform",
        random_state=17,
    )


@pytest.fixture
def miscalibrated_pit():
    y_true = np.full(20, 0.1)
    y_pred = np.broadcast_to(np.array([[0.0, 1.0]]), (y_true.size, 2))
    return pit_histogram(
        y_true,
        y_pred,
        [0.25, 0.75],
        n_bins=3,
    )


def test_plot_pit_histogram_creates_and_returns_axes(calibrated_pit):
    """Create a figure and return its axes when none are supplied."""
    axes = plot_pit_histogram(calibrated_pit)

    assert isinstance(axes, Axes)
    assert len(plt.get_fignums()) == 1
    assert axes.figure is plt.gcf()


def test_plot_pit_histogram_uses_supplied_axes_without_creating_figure(
    calibrated_pit,
):
    """Draw on the provided axes without creating an additional figure."""
    _, axes = plt.subplots()
    before = plt.get_fignums()

    result = plot_pit_histogram(calibrated_pit, ax=axes)

    assert result is axes
    assert plt.get_fignums() == before


def test_plot_pit_histogram_draws_on_each_subplot(calibrated_pit, miscalibrated_pit):
    """Draw separate PIT histograms on both axes of a subplot grid."""
    _, axes = plt.subplots(1, 2)

    first = plot_pit_histogram(calibrated_pit, ax=axes[0])
    second = plot_pit_histogram(miscalibrated_pit, ax=axes[1])

    assert first is axes[0]
    assert second is axes[1]
    assert len(axes[0].patches) == calibrated_pit.density.size
    assert len(axes[1].patches) == miscalibrated_pit.density.size


def test_plot_pit_histogram_bars_match_precomputed_density(calibrated_pit):
    """Draw one bar per bin with heights from the precomputed density."""
    axes = plot_pit_histogram(calibrated_pit)

    assert len(axes.patches) == calibrated_pit.bin_edges.size - 1
    np.testing.assert_allclose(
        [bar.get_height() for bar in axes.patches],
        calibrated_pit.density,
    )


def test_plot_pit_histogram_can_hide_reference_line(calibrated_pit):
    """Omit the uniform reference line when it is disabled."""
    axes = plot_pit_histogram(calibrated_pit, show_reference=False)

    assert not axes.lines


@pytest.mark.parametrize(("show", "expected_calls"), [(True, 1), (False, 0)])
def test_plot_pit_histogram_only_shows_when_requested(
    calibrated_pit, monkeypatch, show, expected_calls
):
    """Call pyplot.show exactly when the show option is enabled."""
    show_calls = []
    monkeypatch.setattr(plt, "show", lambda: show_calls.append(True))

    plot_pit_histogram(calibrated_pit, show=show)

    assert len(show_calls) == expected_calls


def test_plot_pit_histogram_forwards_bar_kwargs(calibrated_pit):
    """Forward bar styling options such as color to the axes."""
    axes = plot_pit_histogram(calibrated_pit, color="magenta")

    np.testing.assert_allclose(axes.patches[0].get_facecolor(), (1.0, 0.0, 1.0, 1.0))


def test_plot_pit_histogram_sets_axis_labels_limits_and_optional_title(
    calibrated_pit,
):
    """Set the PIT labels and range, and apply a supplied title."""
    axes = plot_pit_histogram(calibrated_pit, title="Forecast PIT")

    assert axes.get_xlabel() == "PIT value"
    assert axes.get_ylabel() == "Density"
    assert axes.get_title() == "Forecast PIT"
    assert axes.get_xlim() == (0.0, 1.0)


def test_plot_pit_histogram_rejects_wrong_input_type():
    """Raise a clear TypeError when the input is not a PitHistogram."""
    with pytest.raises(TypeError, match="pit must be a PitHistogram"):
        plot_pit_histogram(object())

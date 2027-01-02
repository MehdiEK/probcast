"""Tests for the optional sharpness plot."""

import pytest

pytest.importorskip("matplotlib")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from probcast.diagnostics import sharpness_from_samples
from probcast.plot import plot_sharpness


@pytest.fixture
def sharpness_result():
    return sharpness_from_samples([[0.0, 1.0, 2.0, 3.0], [0.0, 2.0, 4.0, 6.0]])


def test_plot_sharpness_creates_and_returns_axes(sharpness_result):
    """Create and return axes when none are supplied."""
    axes = plot_sharpness(sharpness_result)

    assert isinstance(axes, Axes)
    assert len(plt.get_fignums()) == 1
    assert axes.figure is plt.gcf()
    assert len([line for line in axes.lines if line.get_marker() == "^"]) == 2


def test_plot_sharpness_draws_on_supplied_axes(sharpness_result):
    """Draw on the provided axes without creating another figure."""
    _, axes = plt.subplots()
    before = plt.get_fignums()

    result = plot_sharpness(sharpness_result, ax=axes)

    assert result is axes
    assert plt.get_fignums() == before
    assert len([line for line in axes.lines if line.get_marker() == "^"]) == 2


def test_plot_sharpness_labels_levels_and_marks_means(sharpness_result):
    """Show central levels in percent and draw one box for each level."""
    axes = plot_sharpness(sharpness_result, title="Forecast sharpness")

    assert [tick.get_text() for tick in axes.get_xticklabels()] == ["50%", "90%"]
    assert axes.get_xlabel() == "Central interval level"
    assert axes.get_ylabel() == "Interval width"
    assert axes.get_title() == "Forecast sharpness"
    mean_markers = [line for line in axes.lines if line.get_marker() == "^"]
    assert len(mean_markers) == sharpness_result.levels.size
    np.testing.assert_allclose(
        [line.get_ydata()[0] for line in mean_markers], sharpness_result.mean_width
    )


def test_plot_sharpness_rejects_wrong_input_type():
    """Raise a clear TypeError when input is not a sharpness result."""
    with pytest.raises(TypeError, match="result must be a SharpnessResult"):
        plot_sharpness(object())

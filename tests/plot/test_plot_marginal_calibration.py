"""Tests for the optional marginal calibration plot."""

import pytest

pytest.importorskip("matplotlib")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from probcast.diagnostics import marginal_calibration_from_samples
from probcast.plot import plot_marginal_calibration


@pytest.fixture
def calibration_result():
    return marginal_calibration_from_samples(
        [0.0, 1.0], [[-1.0, 1.0], [0.0, 2.0]], thresholds=[0.0, 1.0]
    )


def test_plot_marginal_calibration_creates_and_returns_axes(calibration_result):
    """Create and return axes when none are supplied."""
    axes = plot_marginal_calibration(calibration_result)

    assert isinstance(axes, Axes)
    assert len(plt.get_fignums()) == 1
    assert axes.figure is plt.gcf()


def test_plot_marginal_calibration_draws_on_supplied_axes(calibration_result):
    """Draw on the provided axes without creating another figure."""
    _, axes = plt.subplots()
    before = plt.get_fignums()

    result = plot_marginal_calibration(calibration_result, ax=axes)

    assert result is axes
    assert plt.get_fignums() == before
    assert len(axes.lines) == 2
    np.testing.assert_allclose(axes.lines[0].get_ydata(), calibration_result.difference)
    np.testing.assert_array_equal(axes.lines[1].get_ydata(), [0.0, 0.0])


def test_plot_marginal_calibration_sets_labels_and_optional_title(calibration_result):
    """Label both axes and apply a supplied title."""
    axes = plot_marginal_calibration(calibration_result, title="Calibration")

    assert axes.get_xlabel() == "Threshold"
    assert axes.get_ylabel() == "Forecast CDF - Observed CDF"
    assert axes.get_title() == "Calibration"


def test_plot_marginal_calibration_rejects_wrong_input_type():
    """Raise a clear error for values other than a marginal result."""
    with pytest.raises(TypeError, match="result must be a MarginalCalibrationResult"):
        plot_marginal_calibration(object())

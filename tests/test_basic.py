def test_import_probcast():
    import probcast

    assert probcast is not None


def test_import_metrics_from_package():
    from probcast.metrics import (
        crps_ensemble,
        crps_from_quantiles,
        mean_winkler_score,
        pinball_loss,
    )

    assert all(
        callable(metric)
        for metric in (
            crps_ensemble,
            crps_from_quantiles,
            mean_winkler_score,
            pinball_loss,
        )
    )


def test_import_quantile_coverage_from_diagnostics():
    from probcast.diagnostics import (
        QuantileCoverageResult,
        average_interval_width,
        interval_coverage,
        quantile_coverage,
    )

    assert QuantileCoverageResult.__name__ == "QuantileCoverageResult"
    assert callable(quantile_coverage)
    assert callable(average_interval_width)
    assert callable(interval_coverage)

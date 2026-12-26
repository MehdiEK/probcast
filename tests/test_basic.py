def test_import_probcast():
    import probcast

    assert probcast is not None


def test_import_metrics_from_package():
    from probcast.metrics import (
        average_width,
        crps_ensemble,
        crps_from_quantiles,
        interval_coverage,
        mean_winkler_score,
        pinball_loss,
    )

    assert all(
        callable(metric)
        for metric in (
            average_width,
            crps_ensemble,
            crps_from_quantiles,
            interval_coverage,
            mean_winkler_score,
            pinball_loss,
        )
    )


def test_import_quantile_coverage_from_diagnostics():
    from probcast.diagnostics import QuantileCoverageResult, quantile_coverage

    assert QuantileCoverageResult.__name__ == "QuantileCoverageResult"
    assert callable(quantile_coverage)

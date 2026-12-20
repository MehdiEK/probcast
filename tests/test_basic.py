def test_import_probcast():
    import probcast

    assert probcast is not None


def test_import_metrics_from_package():
    from probcast.metrics import (
        CoverageResult,
        average_width,
        crps_ensemble,
        crps_from_quantiles,
        interval_coverage,
        mean_winkler_score,
        pinball_loss,
        quantile_coverage,
    )

    assert CoverageResult.__name__ == "CoverageResult"
    assert all(
        callable(metric)
        for metric in (
            average_width,
            crps_ensemble,
            crps_from_quantiles,
            interval_coverage,
            mean_winkler_score,
            pinball_loss,
            quantile_coverage,
        )
    )

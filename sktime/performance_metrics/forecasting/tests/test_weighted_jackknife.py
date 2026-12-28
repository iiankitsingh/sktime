import numpy as np
import pandas as pd

from sktime.performance_metrics.forecasting import GeometricMeanAbsoluteError
from sktime.performance_metrics.forecasting._base import BaseForecastingErrorMetric


def test_gmae_weighted_jackknife_neutral_point():
    y_true = pd.Series([1.0, 4.0, 16.0])
    y_pred = pd.Series([0.0, 0.0, 0.0])
    weights = np.array([1.0, 2.0, 1.0])

    metric = GeometricMeanAbsoluteError()
    by_idx = metric.evaluate_by_index(y_true, y_pred, sample_weight=weights)
    base_by_idx = BaseForecastingErrorMetric._evaluate_by_index(
        metric, y_true.to_frame(), y_pred.to_frame(), sample_weight=weights
    )

    expected = np.array([-1.2866147, 4.0, 7.3303537])
    np.testing.assert_allclose(by_idx.values, expected, rtol=1e-5)
    np.testing.assert_allclose(by_idx.values, base_by_idx.values, rtol=1e-6)


def test_gmae_weighted_jackknife_zero_weight_and_scale_invariance():
    y_true = pd.Series([1.0, 4.0, 16.0])
    y_pred = pd.Series([0.0, 0.0, 0.0])
    metric = GeometricMeanAbsoluteError()

    w_zero = np.array([0.0, 1.0, 2.0])
    t_val = metric.evaluate(y_true, y_pred, sample_weight=w_zero)
    by_idx_zero = metric.evaluate_by_index(y_true, y_pred, sample_weight=w_zero)
    assert np.isclose(by_idx_zero.iloc[0], t_val)

    by_idx_unw = metric.evaluate_by_index(y_true, y_pred)
    by_idx_scaled = metric.evaluate_by_index(
        y_true, y_pred, sample_weight=np.array([2.0, 2.0, 2.0])
    )
    np.testing.assert_allclose(by_idx_unw.values, by_idx_scaled.values, rtol=1e-6)


def test_gmae_weighted_jackknife_zero_error_matches_base():
    y_true = pd.Series([10.0, 2.0, 3.0, 4.0, 5.0])
    y_pred = pd.Series([2.0, 2.0, 3.5, 4.2, 4.8])
    weights = np.array([10.0, 1.0, 1.0, 1.0, 1.0])

    metric = GeometricMeanAbsoluteError()
    by_idx = metric.evaluate_by_index(y_true, y_pred, sample_weight=weights)
    base_by_idx = BaseForecastingErrorMetric._evaluate_by_index(
        metric, y_true.to_frame(), y_pred.to_frame(), sample_weight=weights
    )
    assert not by_idx.isna().any()
    np.testing.assert_allclose(by_idx.values, base_by_idx.values, rtol=1e-6)

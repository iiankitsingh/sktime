"""Input and output isolation for time-indexed lagged data."""
from contextlib import nullcontext

import pandas as pd
import pytest
from packaging.version import Version

from sktime.transformations.lag import Lag


@pytest.mark.parametrize("index_out", ["original", "extend", "shift"])
@pytest.mark.parametrize("remember_data", [False, True])
@pytest.mark.parametrize("lags", [1, [-2, 0, 3]])
@pytest.mark.parametrize("tz", [None, "UTC"])
@pytest.mark.parametrize("copy_on_write", [False, True])
def test_lag_time_index_isolation(index_out, remember_data, lags, tz, copy_on_write):
    if Version(pd.__version__).major >= 3 and not copy_on_write:
        pytest.skip("Copy-on-Write cannot be disabled on pandas 3")
    context = (
        pd.option_context("mode.copy_on_write", copy_on_write)
        if Version(pd.__version__).major < 3
        else nullcontext()
    )
    with context:
        idx = pd.date_range("2025-01-01", periods=12, freq="D", tz=tz)
        x = pd.DataFrame(
            {"v": range(12), "w": pd.array([1, None, 3] * 4, dtype="Int64")},
            index=idx,
        )
        train = x.iloc[:4].copy()
        test = x.iloc[4:].copy()
        before_train = train.copy(deep=True)
        before_test = test.copy(deep=True)
        transformer = Lag(lags=lags, index_out=index_out, remember_data=remember_data)
        out = transformer.fit(train).transform(test)
        before = out.copy(deep=True)
        out.iloc[0, 0] = 9999
        pd.testing.assert_frame_equal(train, before_train)
        pd.testing.assert_frame_equal(test, before_test)
        second = transformer.transform(test)
        pd.testing.assert_frame_equal(second, before)
        train.iloc[0, 0] = 8888
        test.iloc[0, 0] = 7777
        pd.testing.assert_frame_equal(second, before)

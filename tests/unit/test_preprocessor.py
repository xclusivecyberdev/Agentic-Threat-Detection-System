"""Unit tests for preprocessing utilities."""
import numpy as np
from src.preprocessing.windowing import create_windows


def test_windowing_shape():
    X = np.random.randn(200, 78).astype(np.float32)
    y = np.random.randint(0, 15, 200).astype(np.int64)
    Xw, yw = create_windows(X, y, window_size=50)
    assert Xw.shape == (150, 50, 78)
    assert yw.shape == (150,)


def test_windowing_labels_aligned():
    X = np.random.randn(100, 5).astype(np.float32)
    y = np.arange(100, dtype=np.int64)
    _, yw = create_windows(X, y, window_size=10)
    # last label in each window should be index window_size-1, window_size, ...
    assert yw[0] == 9
    assert yw[1] == 10

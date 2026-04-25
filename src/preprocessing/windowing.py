"""Sliding window creator for LSTM sequential input."""
import numpy as np


def create_windows(X: np.ndarray, y: np.ndarray, window_size: int = 50):
    """Convert flat feature rows into overlapping temporal windows."""
    Xw, yw = [], []
    for i in range(len(X) - window_size):
        Xw.append(X[i: i + window_size])
        yw.append(y[i + window_size - 1])
    return np.array(Xw, dtype=np.float32), np.array(yw, dtype=np.int64)

import numpy as np


def rmsle(y_true, y_pred):
    """Root Mean Squared Logarithmic Error (metric của cuộc thi)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), 0, None)
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))

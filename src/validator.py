import numpy as np

def validate_dataset(X: np.ndarray, y: np.ndarray) -> None:
    if X is None or y is None or len(X) == 0 or len(y) == 0:
        raise ValueError("Dataset cannot be empty.")

    if len(X) != len(y):
        raise ValueError(f"Mismatched sample counts: X={len(X)}, y={len(y)}.")

    if np.isnan(X).any() or np.isinf(X).any():
        raise ValueError("Features contain NaN or infinite values.")

    if np.isnan(y).any():
        raise ValueError("Target contains NaN values.")

    unique_classes = np.unique(y)
    if len(unique_classes) < 2:
        raise ValueError(f"Classification requires at least 2 classes, got {len(unique_classes)}.")

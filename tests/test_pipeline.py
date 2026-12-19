from pathlib import Path
import numpy as np
import pytest

from src.config import ExperimentConfig
from src.pipeline import F1RaceWinPipeline
from src.strategies import get_model_strategy
from src.validator import validate_dataset

def test_validator_rejects_empty_data() -> None:
    with pytest.raises(ValueError, match="empty"):
        validate_dataset(np.array([]), np.array([]))

def test_validator_rejects_nan_values() -> None:
    X = np.array([[1.0, np.nan], [2.0, 3.0]])
    y = np.array([0, 1])
    with pytest.raises(ValueError, match="NaN"):
        validate_dataset(X, y)

def test_validator_rejects_single_class() -> None:
    X = np.array([[1.0, 2.0], [3.0, 4.0]])
    y = np.array([1, 1])
    with pytest.raises(ValueError, match="at least 2 classes"):
        validate_dataset(X, y)

def test_no_data_leakage_in_preprocessing() -> None:
    cfg = ExperimentConfig(model_name="logreg", random_state=42)
    pipeline = F1RaceWinPipeline(cfg, get_model_strategy("logreg", 42))

    X_train = np.array([[0.0, 10.0], [2.0, 20.0]])
    X_test_normal = np.array([[1.0, 15.0]])
    X_test_outliers = np.array([[10000.0, 99999.0]])

    X_tr_1, _ = pipeline.preprocess_data(X_train, X_test_normal)
    mean_after_first = pipeline.scaler.mean_.copy()

    X_tr_2, _ = pipeline.preprocess_data(X_train, X_test_outliers)
    mean_after_second = pipeline.scaler.mean_.copy()

    np.testing.assert_allclose(mean_after_first, mean_after_second)
    np.testing.assert_allclose(X_tr_1, X_tr_2)

def test_pipeline_end_to_end_reproducibility(tmp_path: Path) -> None:
    out1 = tmp_path / "run1.json"
    out2 = tmp_path / "run2.json"

    cfg1 = ExperimentConfig(model_name="rf", random_state=42, output_path=str(out1))
    cfg2 = ExperimentConfig(model_name="rf", random_state=42, output_path=str(out2))

    rep1 = F1RaceWinPipeline(cfg1, get_model_strategy("rf", 42)).run()
    rep2 = F1RaceWinPipeline(cfg2, get_model_strategy("rf", 42)).run()

    assert out1.exists()
    assert rep1["status"] == "SUCCESS"
    assert rep1["value"] == rep2["value"]

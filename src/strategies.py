from typing import Protocol
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

class ModelStrategy(Protocol):
    @property
    def name(self) -> str:
        ...

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        ...

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        ...

class LogisticRegressionStrategy:
    def __init__(self, random_state: int) -> None:
        self._model = LogisticRegression(random_state=random_state, max_iter=500)

    @property
    def name(self) -> str:
        return "LogisticRegression"

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        self._model.fit(X_train, y_train)

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        return self._model.predict(X_test)

class RandomForestStrategy:
    def __init__(self, random_state: int) -> None:
        self._model = RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=random_state,
        )

    @property
    def name(self) -> str:
        return "RandomForestClassifier"

    def fit(self, X_train: np.ndarray, y_train: np.ndarray) -> None:
        self._model.fit(X_train, y_train)

    def predict(self, X_test: np.ndarray) -> np.ndarray:
        return self._model.predict(X_test)

_MODEL_REGISTRY: dict[str, type] = {
    "logreg": LogisticRegressionStrategy,
    "rf": RandomForestStrategy,
}

def get_model_strategy(model_name: str, random_state: int) -> ModelStrategy:
    strategy_cls = _MODEL_REGISTRY.get(model_name.lower())
    if strategy_cls is None:
        available = ", ".join(_MODEL_REGISTRY.keys())
        raise ValueError(f"Unknown model '{model_name}'. Available models: {available}")
    return strategy_cls(random_state=random_state)

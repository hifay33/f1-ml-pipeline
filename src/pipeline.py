from abc import ABC, abstractmethod
from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from src.config import ExperimentConfig
from src.strategies import ModelStrategy
from src.validator import validate_dataset

class BaseMLPipeline(ABC):
    """Template Method: фиксирует последовательность этапов ML-эксперимента."""

    def __init__(self, config: ExperimentConfig, model_strategy: ModelStrategy) -> None:
        self.config = config
        self.model = model_strategy
        self.scaler = StandardScaler()

    def run(self) -> dict:
        start_time = time.perf_counter()

        X, y = self.load_data()
        validate_dataset(X, y)

        X_train, X_test, y_train, y_test = self.split_data(X, y)
        X_train_scaled, X_test_scaled = self.preprocess_data(X_train, X_test)

        self.model.fit(X_train_scaled, y_train)
        predictions = self.model.predict(X_test_scaled)
        metric_value = self.evaluate(y_test, predictions)

        duration = round(time.perf_counter() - start_time, 4)
        report = {
            "status": "SUCCESS",
            "duration_sec": duration,
            "config": asdict(self.config),
            "model": self.model.name,
            "metric": "accuracy",
            "value": round(float(metric_value), 4),
        }

        self.save_report(report)
        return report

    @abstractmethod
    def load_data(self) -> tuple[np.ndarray, np.ndarray]:
        """Загрузка или генерация данных реализуется в подклассе."""

    def split_data(
        self, X: np.ndarray, y: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        return train_test_split(
            X,
            y,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
            stratify=y,
        )

    def preprocess_data(
        self, X_train: np.ndarray, X_test: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        return X_train_scaled, X_test_scaled

    def evaluate(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        return float(accuracy_score(y_true, y_pred))

    def save_report(self, report: dict) -> None:
        output_file = Path(self.config.output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with output_file.open("w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)

class F1RaceWinPipeline(BaseMLPipeline):
    """Учебный синтетический датасет: прогноз победы пилота в гонке Формулы-1."""

    def load_data(self) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(self.config.random_state)
        n = self.config.n_samples

        # Признаки:
        # 0: стартовая позиция (1..20)
        # 1: дельта гоночного темпа к лидеру (сек/круг)
        # 2: время пит-стопа (сек)
        # 3: количество обгонов за гонку
        grid_pos = rng.integers(1, 21, size=n)
        pace_delta = rng.normal(loc=0.5, scale=0.4, size=n)
        pit_time = rng.normal(loc=2.6, scale=0.4, size=n)
        overtakes = rng.integers(0, 12, size=n)

        X = np.column_stack([grid_pos, pace_delta, pit_time, overtakes]).astype(float)

        # Целевая переменная: 1 — победа в гонке, 0 — без победы
        win_score = (
            -0.35 * grid_pos
            - 2.2 * pace_delta
            - 0.8 * pit_time
            + 0.15 * overtakes
            + rng.normal(0, 0.5, size=n)
        )
        y = (win_score > np.percentile(win_score, 75)).astype(int)
        return X, y

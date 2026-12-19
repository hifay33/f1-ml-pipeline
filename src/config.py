from dataclasses import dataclass

@dataclass(frozen=True)
class ExperimentConfig:
    dataset_name: str = "f1_race_win_synthetic"
    n_samples: int = 300
    test_size: float = 0.2
    random_state: int = 42
    model_name: str = "logreg"
    output_path: str = "artifacts/logreg_report.json"

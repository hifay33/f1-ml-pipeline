{
  "status": "SUCCESS",
  "duration_sec": 0.0079,
  "config": {
    "dataset_name": "f1_race_win_synthetic",
    "n_samples": 300,
    "test_size": 0.2,
    "random_state": 42,
    "model_name": "logreg",
    "output_path": "artifacts/logreg_report.json"
  },
  "model": "LogisticRegression",
  "metric": "accuracy",
  "value": 0.9667
}

{
  "status": "SUCCESS",
  "duration_sec": 0.0951,
  "config": {
    "dataset_name": "f1_race_win_synthetic",
    "n_samples": 300,
    "test_size": 0.2,
    "random_state": 42,
    "model_name": "rf",
    "output_path": "artifacts/rf_report.json"
  },
  "model": "RandomForestClassifier",
  "metric": "accuracy",
  "value": 0.95
}

======================================================================================================= test session starts =======================================================================================================
platform win32 -- Python 3.14.7, pytest-9.2.0, pluggy-1.7.0 -- C:\Users\Ro\PycharmProjects\PythonProject1\f1-ml-pipeline\.venv\Scripts\python.exe
cachedir: .pytest_cache
rootdir: C:\Users\Ro\PycharmProjects\PythonProject1\f1-ml-pipeline
configfile: pyproject.toml
collected 5 items                                                                                                                                                                                                                  

tests/test_pipeline.py::test_validator_rejects_empty_data PASSED                                                                                                                                                             [ 20%]
tests/test_pipeline.py::test_validator_rejects_nan_values PASSED                                                                                                                                                             [ 40%]
tests/test_pipeline.py::test_validator_rejects_single_class PASSED                                                                                                                                                           [ 60%]
tests/test_pipeline.py::test_no_data_leakage_in_preprocessing PASSED                                                                                                                                                         [ 80%]
tests/test_pipeline.py::test_pipeline_end_to_end_reproducibility PASSED                                                                                                                                                      [100%]

======================================================================================================== 5 passed in 1.36s ========================================================================================================
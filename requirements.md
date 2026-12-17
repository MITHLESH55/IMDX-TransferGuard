# Assignment Requirements Traceability

| Requirement                            | Implementation                                                         | Evidence / status                                                                                                                  |
| -------------------------------------- | ---------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------- |
| Audit the dataset and identify leakage | `src/transferguard/data_audit.py`                                      | `reports/data_audit.md`, `reports/data_audit.json`                                                                                 |
| Exclude post-completion fields         | `src/transferguard/modeling.py`, `src/transferguard/validation.py`     | Model uses 13 eligible features; leakage fields are rejected                                                                       |
| Demonstrate leakage impact             | `src/transferguard/validation_experiments.py`                          | `reports/validation_strategy_comparison.csv`; leaky diagnostic is explicitly not deployable                                        |
| Time-based validation                  | `src/transferguard/validation.py`                                      | Chronological development and final holdout split                                                                                  |
| Tenant-grouped validation              | `src/transferguard/validation.py`                                      | 48 training tenants and 12 held-out tenants                                                                                        |
| Compare at least three models          | `src/transferguard/modeling.py`, `src/transferguard/train_models.py`   | Dummy, Logistic Regression and LightGBM                                                                                            |
| Tune gradient boosting                 | `src/transferguard/tune_lightgbm.py`                                   | Four LightGBM configurations compared on chronological development validation; results in `reports/lightgbm_tuning_comparison.csv` |
| Probability calibration                | `src/transferguard/calibration.py`                                     | `reports/calibration_comparison.csv`, `reports/calibration_raw_vs_calibrated.csv`                                                  |
| Reliability and calibration metrics    | `src/transferguard/reliability.py`, `src/transferguard/calibration.py` | Reliability diagrams, Brier score and ECE                                                                                          |
| Cost-derived decision threshold        | `src/transferguard/decision_engine.py`                                 | Threshold derived from costs 20 and 2                                                                                              |
| OOD detection and review               | `src/transferguard/ood.py`, `src/transferguard/decision_engine.py`     | Unknown categories and out-of-range numerical values trigger review                                                                |
| Drift analysis on an unlabeled batch   | `src/transferguard/drift.py`                                           | PSI and KS results in `reports/`                                                                                                   |
| Top three feature-based reasons        | `src/transferguard/local_explanations.py`, `src/transferguard/api.py`  | Three additive Logistic Regression contributions returned per prediction                                                           |
| Single and batch prediction API        | `src/transferguard/api.py`                                             | `/predict` and `/predict/batch`; API tests                                                                                         |
| Input validation and HTTP 422          | `src/transferguard/api.py`                                             | Pydantic validation and API tests                                                                                                  |
| Batch performance target               | `src/transferguard/api.py`                                             | 1,000-row batch tested locally and in Docker; measured Docker time approximately 0.284 seconds                                     |
| CSV prediction command                 | `src/transferguard/predict_csv.py`                                     | `future.csv` to `pred.csv` workflow; input includes `job_id`, `job_start_ts` and 13 model features                                 |
| Docker deployment                      | `Dockerfile`, `compose.yaml`                                           | Local Docker container built, healthy and prediction-tested                                                                        |
| Reproducible Makefile workflow         | `Makefile`                                                             | `run`, `predict` and Docker targets; dry-run verified                                                                              |
| Public hosted API URL                  | Not completed                                                          | Local Docker is the stand-in; no public deployment is claimed                                                                      |
| Written decisions and limitations      | `decisions.md`                                                         | Six decision questions answered using measured results                                                                             |
| AI assistance disclosure               | `ai_usage_log.md`                                                      | Actual assistance and observed corrections documented                                                                              |

## Known outstanding items and limitations

- No public cloud API deployment has been completed. Local Docker is the documented stand-in.
- The final chronological holdout of 8,000 rows remains reserved; no final-holdout performance claim is made.
- The cost-derived alert policy produces a very high alert rate on temporal validation. This is documented as an operational limitation.
- Tenant-held-out validation sends all records to REVIEW because the tenants are unfamiliar. A production onboarding/review workflow is not implemented.
- Drift analysis is offline; continuous monitoring and automatic retraining are not implemented.
- The API uses the tested Logistic Regression sigmoid-calibrated artifact. Tuned LightGBM is the strongest chronological validation candidate, but has not been integrated into the API explanation and deployment pipeline.

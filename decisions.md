# Decisions and assumptions

## 1. Leakage audit

Prediction is made at job start. The target is `failed` (1 = failure, 0 = success).

The model uses 13 prediction-time features. `job_id` is retained for identification but excluded from model training.

The following post-completion fields are excluded:

- `actual_duration_s`
- `retry_count`
- `partial_bytes_transferred`
- `error_code`

The least obvious leakage field is `error_code`: it is missing for all 31,821 successful jobs, making its missingness itself strongly associated with the target.

An intentionally leaky Logistic Regression diagnostic achieved ROC-AUC 1.0 and PR-AUC 1.0 on temporal validation data. This is evidence of target leakage, not a deployable result. The diagnostic is excluded from model selection.

## 2. Validation strategy

The latest 20% of the chronologically ordered dataset (8,000 rows) was reserved as a final holdout. The earlier 32,000 rows were used for development.

The primary evaluation uses chronological partitions:

- Model fitting: 20,480 rows.
- Calibration: 5,120 rows.
- Validation: 6,400 rows.
- Final holdout: 8,000 rows, not used for model selection or calibration.

Random splitting is reported only as a comparison.

For Logistic Regression, random validation produced ROC-AUC 0.6141, compared with 0.6027 under temporal validation. For tuned LightGBM, random validation produced ROC-AUC 0.6135, compared with 0.6146 under temporal validation.

The results show that random splitting is not consistently optimistic across models. However, it does not reproduce the future-prediction setting and is not the primary estimate of future performance.

Tenant-held-out validation contains 12 tenants absent from the training tenants. The tuned LightGBM achieved ROC-AUC 0.6110, PR-AUC 0.2935 and Brier score 0.1632 on this split. All held-out validation records were flagged as OOD because their tenant identifiers were unfamiliar. The resulting review rate was 100%.

This demonstrates the current system's conservative behaviour for entirely unseen tenants. The metrics describe model discrimination and probability error before the OOD review override; they do not mean the system automatically makes predictions for those tenants.

## 3. Model choice, calibration and cost threshold

The evaluated models are:

- Dummy prior baseline.
- Logistic Regression.
- LightGBM.

Four LightGBM configurations were evaluated using chronological development validation. The selected configuration by PR-AUC uses 200 estimators, learning rate 0.05, 15 leaves and 20 minimum child samples.

The best tuned LightGBM configuration achieved ROC-AUC 0.6160, PR-AUC 0.2892 and Brier score 0.1604 in the tuning comparison.

After calibration, the chronological validation results were:

| Model               | Calibration | ROC-AUC | PR-AUC |  Brier |    ECE |
| ------------------- | ----------- | ------: | -----: | -----: | -----: |
| Logistic Regression | Sigmoid     |  0.6027 | 0.2865 | 0.1610 | 0.0048 |
| Logistic Regression | Isotonic    |  0.6013 | 0.2723 | 0.1614 | 0.0070 |
| Tuned LightGBM      | Sigmoid     |  0.6146 | 0.2866 | 0.1605 | 0.0049 |
| Tuned LightGBM      | Isotonic    |  0.6133 | 0.2760 | 0.1605 | 0.0055 |
| Dummy               | Sigmoid     |  0.5000 | 0.2083 | 0.1649 | 0.0058 |

Tuned LightGBM sigmoid has the strongest chronological validation ROC-AUC and a marginally higher PR-AUC than Logistic Regression sigmoid. Its Brier score is also slightly lower. The differences are relatively small.

The API continues to use Logistic Regression with sigmoid calibration. This is an explicit engineering and integration decision: the existing API artifact, SHAP LinearExplainer workflow, local feature-contribution explanations and Docker deployment have been implemented and tested with Logistic Regression. Switching the API to LightGBM would require a separately tested tree-explanation and deployment integration. Therefore, the tuned LightGBM is the strongest validation candidate, but it is not currently the deployed API model.

The supplied costs are:

- Missed failure: 20.
- False alarm: 2.
- Human review: 4.

The alert/no-alert decision boundary is derived by equating the expected costs:

- Alert cost = 2 × (1 - p)
- No-alert cost = 20 × p
- Threshold = 2 / (20 + 2) = 0.0909, or approximately 9.09%.

If false-alarm cost doubles from 2 to 4, the new boundary becomes 4 / (20 + 4) = 0.1667, or approximately 16.67%.

The calibrated sigmoid operational evaluation produced alert rates of approximately 99.98% for Logistic Regression and 99.91% for tuned LightGBM on temporal validation. Isotonic LightGBM produced an alert rate of approximately 98.30%.

These results show an important operational limitation: most predicted probabilities exceed the cost-derived threshold. The threshold has not been changed merely to make the alert rate look better.

The review cost is 4. The implementation uses review as an OOD override. It does not select review through ordinary minimum-cost comparison because the cheaper of alert and no-alert costs is never greater than 2 when probabilities are between 0 and 1.

## 4. Abstention and review trade-off

The OOD detector is fitted on model-fitting data only. It flags:

- Previously unseen categorical values.
- Numerical values outside the observed fitting-data minimum and maximum.

On chronological validation, 1 of 6,400 jobs was flagged for review (approximately 0

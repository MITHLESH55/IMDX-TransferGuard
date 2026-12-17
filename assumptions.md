# Assumptions, Constraints and Stand-ins

## Data and prediction assumptions

1. A prediction is requested at job start.
2. The target column `failed` represents whether the transfer eventually failed.
3. `job_id` is an identifier and is not a predictive feature.
4. `actual_duration_s`, `retry_count`, `partial_bytes_transferred` and `error_code` are unavailable at prediction time and are excluded.
5. The 13 remaining eligible fields are assumed to be available and correctly populated at prediction time.
6. The supplied dataset is representative only of the observation period and tenants it contains. Generalisation to future production traffic is not established.

## Validation assumptions

1. Rows are ordered by `job_start_ts` for chronological evaluation.
2. The latest 20% of the dataset is reserved as a final chronological holdout.
3. The earlier 80% is used for development, model fitting, calibration and validation.
4. Random splitting is included only as a comparison.
5. Tenant-held-out evaluation tests behaviour on tenants absent from the fitting data.
6. No final-holdout performance is claimed in the current reports.

## Cost and decision assumptions

The supplied cost matrix is treated as fixed:

- Missed failure: 20
- False alarm: 2
- Human review: 4

The 9.09% alert threshold is derived by comparing the expected costs of alerting and not alerting. The implementation sends OOD inputs to review as a conservative override. It does not claim that review is the minimum-cost action for every probability.

The supplied costs are assumed to represent relative operational costs. Their real-world monetary or business interpretation has not been independently verified.

## OOD assumptions

1. Categorical values absent from fitting data are treated as unfamiliar.
2. Numerical values outside the observed fitting-data range are treated as unfamiliar.
3. Being inside the observed range does not guarantee that an input is safe or representative.
4. OOD detection is a simple guardrail, not a complete novelty detector.
5. New tenants require an onboarding or human-review process.

## Drift assumptions

PSI thresholds are used as practical monitoring bands:
- PSI below 0.10: LOW
- PSI from 0.10 to below 0.20: MODERATE
- PSI 0.20 or above: HIGH

These thresholds are not universal guarantees. KS p-values are sensitive to sample size and should be interpreted with effect size and PSI.

The current drift analysis is offline and does not implement continuous monitoring, alerting or automatic retraining.

## Deployment stand-ins and limitations

| Requested capability | Current implementation | Limitation |
|---|---|---|
| Public prediction API | FastAPI application tested locally and in Docker | Public Render URL: https://imdx-transferguard.onrender.com; free-tier cold starts may occur |
| Container deployment | Dockerfile and Docker Compose | Local Docker verified; public API is additionally deployed on Render |
| Batch API performance | 1,000-row batch tested in Docker | Local benchmark is not a production network-load guarantee |
| Model artifact availability | Calibrated Logistic Regression artifact tracked in the repository | Artifact is specific to the current training run and must be regenerated when the model is retrained |
| Live drift monitoring | Offline PSI and KS comparison | No scheduled monitoring service |
| Human review workflow | API returns REVIEW for OOD inputs | No human-review queue or reviewer interface |

## Environment configuration

The current application does not read environment variables. `.env.example` is provided to make this explicit rather than suggesting unsupported configuration.

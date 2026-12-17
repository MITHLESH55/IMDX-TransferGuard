# IMDX TransferGuard
**Intelligent Data Transfer Failure Prediction & Early-Warning System**

IMDX TransferGuard predicts the probability of a data-transfer job failing using information available at job start. It provides calibrated probabilities, cost-aware decisions, out-of-distribution (OOD) detection, feature explanations, drift analysis, CSV inference, and a FastAPI service.

## Architecture

```text
   +----------------------------------------+
  /                                        /|
 +----------------------------------------+ |
 | 1. INPUT                               | +
 |    API request or CSV file             |/
 +----------------------------------------+
                     |
                     v
   +----------------------------------------+
  /                                        /|
 +----------------------------------------+ |
 | 2. FEATURES                            | +
 |    13 prediction-time features         |/
 +----------------------------------------+
                     |
                     v
   +----------------------------------------+
  /                                        /|
 +----------------------------------------+ |
 | 3. MODEL                               | +
 |    Logistic Regression + sigmoid       |/
 +----------------------------------------+
                     |
                     v
   +----------------------------------------+
  /                                        /|
 +----------------------------------------+ |
 | 4. DECISION                            | +
 |    OOD check + cost-aware policy       |/
 +----------------------------------------+
                     |
                     v
   +----------------------------------------+
  /                                        /|
 +----------------------------------------+ |
 | 5. OUTPUT                              | +
 |    ALERT / NO_ALERT / REVIEW           |/
 +----------------------------------------+
```

## 1. Project status
Implemented:
- Dataset audit and leakage analysis.
- Chronological and tenant-held-out validation.
- Baseline, Logistic Regression, and LightGBM model comparison.
- Four-configuration LightGBM tuning experiment.
- Sigmoid and isotonic probability calibration.
- Cost-aware decision engine.
- OOD detection and REVIEW decisions.
- SHAP-based global and local explanations.
- PSI and KS drift analysis.
- FastAPI single and batch prediction.
- CSV inference with future timestamp validation.
- Automated tests and local Docker deployment.

The final chronological holdout of 8,000 rows remains reserved. Its performance is not claimed.

## 2. Dataset and feature contract
The supplied dataset contains 40,000 rows, 20 columns, and an observed failure rate of approximately 20.45%.

The model uses 13 prediction-time features.

**Categorical:** `tenant_id`, `file_type`, `protocol`, `source`, `region`

**Numerical:** `size_mb`, `hour_of_day`, `day_of_week`, `concurrent_jobs`, `queue_depth`, `dest_latency_ms`, `chunk_size_mb`, `quota_warning`

`job_id` is an identifier, not a model feature.

The following post-completion fields are excluded: `actual_duration_s`, `retry_count`, `partial_bytes_transferred`, `error_code`

The target is `failed` (1 = failure, 0 = success).

## 3. Validation strategy
The primary evaluation uses chronological validation.

- Latest 20%: 8,000-row final holdout.
- Development data: 32,000 rows.
- Model fitting: 20,480 rows.
- Calibration: 5,120 rows.
- Validation: 6,400 rows.

```text
    +-------------+-------------+-------------+-------------+
   /             /             /             /             /|
  +-------------+-------------+-------------+-------------+ |
  |  MODEL FIT  | CALIBRATION | VALIDATION  |   HOLDOUT   | +
  |   20,480    |    5,120    |    6,400    |    8,000    |/
  +-------------+-------------+-------------+-------------+
   older -----------------------------------------> newer
```

A tenant-held-out experiment also uses 48 training tenants and 12 held-out tenants, with no tenant overlap.

Random splitting is included only as a comparison, not as the primary estimate of future performance.

## 4. Model training and tuning
Three model types are compared:
- DummyClassifier baseline.
- Logistic Regression.
- LightGBM.

LightGBM was evaluated using four configurations on the chronological development validation set.

The selected configuration by PR-AUC was:

| Parameter | Value |
|---|---|
| n_estimators | 200 |
| learning_rate | 0.05 |
| num_leaves | 15 |
| min_child_samples | 20 |

Tuning results:

| Configuration | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| Baseline | 0.6072 | 0.2764 | 0.1622 |
| Smaller tree | 0.6160 | 0.2892 | 0.1604 |
| Lower learning rate | 0.6066 | 0.2775 | 0.1619 |
| Larger tree | 0.5944 | 0.2704 | 0.1645 |

The final chronological holdout was not used for tuning.

## 5. Calibration results
Both sigmoid and isotonic calibration were evaluated.

| Model | Calibration | ROC-AUC | PR-AUC | Brier | ECE |
|---|---|---|---|---|---|
| Logistic Regression | Sigmoid | 0.6027 | 0.2865 | 0.1610 | 0.0048 |
| Logistic Regression | Isotonic | 0.6013 | 0.2723 | 0.1614 | 0.0070 |
| Tuned LightGBM | Sigmoid | 0.6146 | 0.2866 | 0.1605 | 0.0049 |
| Tuned LightGBM | Isotonic | 0.6133 | 0.2760 | 0.1605 | 0.0055 |
| Dummy | Sigmoid | 0.5000 | 0.2083 | 0.1649 | 0.0058 |

Tuned LightGBM has the strongest validation ROC-AUC and slightly higher PR-AUC than Logistic Regression. Its sigmoid calibration also has a slightly lower Brier score.

The API currently uses Logistic Regression with sigmoid calibration. This keeps the tested API, stored explanation baseline, SHAP LinearExplainer, and Docker artifact consistent. LightGBM remains a separately evaluated candidate rather than an unverified API replacement.

## 6. Cost-aware decision policy
The supplied cost assumptions are:
- Missed failure: 20
- False alarm: 2
- Human review: 4

For a calibrated failure probability p:

```text
Alert cost    = 2 × (1 - p)
No-alert cost = 20 × p
```

The theoretical alert threshold is: 2 / (20 + 2) = 0.0909 (9.09%).

Decisions: `1` = ALERT, `0` = NO_ALERT, `-1` = REVIEW

```text
                    +----------------+
                    |   JOB INPUT    |
                    +----------------+
                            |
                            v
                    +----------------+   yes   +-------------+
                    |      OOD?      |-------->| REVIEW (-1) |
                    +----------------+         +-------------+
                            | no
                            v
                    +----------------+
                    |  p vs. 9.09%   |
                    +----------------+
                      |            |
                 above|            |below
                      v            v
               +-----------+  +--------------+
               | ALERT (1) |  | NO_ALERT (0) |
               +-----------+  +--------------+
```

OOD inputs are routed to REVIEW. This is an explicit safety override, not the result of ordinary minimum-cost selection: the review cost of 4 exceeds the minimum of the alert and no-alert costs under the supplied 20:2 assumptions.

The temporal validation alert rate is approximately 99.9% for the calibrated models. This is an important limitation: the current cost assumptions produce a highly aggressive alert policy.

## 7. OOD and drift monitoring
The OOD reference is fitted only on model-fitting data.

It detects:
- Unfamiliar categorical values.
- Numerical values outside the fitting-data minimum and maximum.

Drift monitoring compares fitting data with a later validation population using:
- Population Stability Index (PSI).
- Kolmogorov-Smirnov (KS) tests for numerical features.

PSI thresholds:
- Below 0.10: LOW
- 0.10 to below 0.20: MODERATE
- 0.20 or above: HIGH

These are practical monitoring thresholds, not universal guarantees. Drift analysis is offline; continuous production monitoring is not implemented.

SHAP contributions are expressed in model log-odds space. They are model explanations, not causal effects.

## 8. Setup
Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 9. Reproduce the workflow
The complete workflow is available through GNU Make:

```bash
make run
```

On this Windows setup, GNU Make is installed as mingw32-make:

```powershell
mingw32-make run
```

The workflow runs:
1. Data audit.
2. LightGBM tuning.
3. Candidate model training.
4. Calibration.
5. Reliability diagrams.
6. Operational policy evaluation.
7. SHAP explanations.
8. Drift analysis.
9. Validation strategy comparison.

Individual modules can also be run with `python -m src.transferguard.MODULE_NAME`.

Generated reports are written under `reports/` and model artifacts under `artifacts/`.

## 10. CSV prediction
The input CSV must contain exactly 15 columns:
- `job_id`
- `job_start_ts`
- The 13 prediction-time model features.

`job_start_ts` must be a valid UTC-convertible timestamp on or after 2026-07-01 00:00 UTC. It is validated but excluded from model features.

Example:

```bash
python -m src.transferguard.predict_csv --input future.csv --output pred.csv
```

Or:

```powershell
mingw32-make predict INPUT=future.csv OUTPUT=pred.csv
```

The output contains exactly: `job_id`, `p_fail`, `decision`

Decision codes are 1, 0, and -1.

## 11. API
Start locally:

```bash
python -m uvicorn src.transferguard.api:app --reload
```

Endpoints:
- `GET /health`
- `POST /predict`
- `POST /predict/batch`
- `GET /docs`

The API validates inputs with Pydantic, rejects unexpected fields, returns calibrated probabilities and the top three feature contributions, and supports batches up to 10,000 jobs.

## 12. Docker
The calibrated Logistic Regression artifact must exist before building the Docker image.

```powershell
docker compose build
docker compose up -d
docker compose ps
Invoke-RestMethod http://localhost:8000/health
```

Stop:

```powershell
docker compose down
```

Docker deployment was verified locally. A public cloud deployment URL has not been provisioned.

## 13. Tests and performance
Run:

```bash
python -m pytest -q
```

Latest verified test result: 42 passed.

The 1,000-row batch API was benchmarked locally:
- In-process TestClient: approximately 0.0342 seconds in an earlier run.
- Docker HTTP batch: approximately 0.2838 seconds in an earlier run.

These are local functional measurements, not production network-load guarantees.

## 14. Limitations and assumptions
- Evaluation uses the supplied synthetic dataset, not live customer data.
- The final chronological holdout remains unused.
- The alert policy is highly aggressive under the supplied cost assumptions.
- OOD detection uses known categories and numeric training ranges; it cannot identify every unfamiliar scenario.
- Tenant-held-out evaluation routes unseen tenants to REVIEW.
- Drift monitoring is offline.
- SHAP contributions are not causal explanations.
- No public cloud deployment or live monitoring service is claimed.
- Review workflow, human feedback, and real operational costs require real-world validation.

See `decisions.md` and `assumptions.md` for detailed decisions and limitations.

## 15. Main repository structure

```text
IMDX-TransferGuard/
├── data/
├── reports/
├── artifacts/
├── src/transferguard/
│   ├── api.py
│   ├── calibration.py
│   ├── data_audit.py
│   ├── decision_engine.py
│   ├── drift.py
│   ├── explainability.py
│   ├── local_explanations.py
│   ├── modeling.py
│   ├── ood.py
│   ├── operational_evaluation.py
│   ├── predict_csv.py
│   ├── reliability.py
│   ├── train_models.py
│   ├── tune_lightgbm.py
│   ├── validation.py
│   └── validation_experiments.py
├── tests/
├── Dockerfile
├── compose.yaml
├── Makefile
├── requirements.txt
├── requirements-docker.txt
├── decisions.md
├── assumptions.md
├── requirements.md
└── ai_usage_log.md
```

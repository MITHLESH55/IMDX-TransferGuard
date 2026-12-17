 <div align="center">

# 🛡️ IMDX TransferGuard

### Intelligent Data Transfer Failure Prediction & Early-Warning System

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-2E7D32?style=for-the-badge)
![Docker](https://img.shields.io/badge/Docker-2496ED?style=for-the-badge&logo=docker&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-42%20passed-brightgreen?style=for-the-badge)

[Overview](#-overview) • [Architecture](#️-architecture) • [Results](#-model-results) • [Quick Start](#-quick-start) • [API](#-api) • [Limitations](#️-limitations-and-assumptions)

</div>

---

## 📌 Overview

IMDX TransferGuard predicts the probability that a data-transfer job will fail, **using only information available at job start**. It returns a calibrated probability and a cost-aware decision: **ALERT**, **NO_ALERT** or **REVIEW**.

| ✨ Capability     | What is implemented                                                            |
| ----------------- | ------------------------------------------------------------------------------ |
| 🔍 Data quality   | Dataset audit and leakage analysis                                             |
| 🧪 Validation     | Chronological and tenant-held-out evaluation                                   |
| 🤖 Modeling       | Baseline, Logistic Regression and LightGBM (4 configurations)                  |
| 🎯 Calibration    | Sigmoid and isotonic                                                           |
| 💰 Decisions      | Cost-aware engine with OOD-based REVIEW                                        |
| 🧠 Explainability | Global and local SHAP explanations                                             |
| 📈 Monitoring     | Offline PSI and KS drift analysis                                              |
| 🚀 Serving        | FastAPI (single and batch), CSV inference, Docker and public Render deployment |

---

## 🏗️ Architecture

```mermaid
flowchart TD
    A["📥 Input<br/>API request or CSV file"] --> B["🧩 Features<br/>13 prediction-time features"]
    B --> C["🤖 Model<br/>Logistic Regression + Sigmoid"]
    C --> D["⚖️ Decision<br/>OOD check + cost-aware policy"]
    D --> E["🚨 ALERT"]
    D --> F["✅ NO_ALERT"]
    D --> G["👤 REVIEW"]
```

## 🔄 End-to-End Pipeline

```mermaid
flowchart TD
    A["Data Audit + Leakage Check"] --> B["Chronological Split"]
    B --> C["Model Fit"]
    B --> D["Calibration"]
    B --> E["Validation"]
    C --> F["Calibrated Model"]
    D --> F
    E --> G["Policy Evaluation + SHAP + Drift"]
    F --> G
    F --> H["FastAPI / CSV Inference"]
```

---

## 📊 Dataset and Feature Contract

The supplied synthetic dataset has **40,000 rows**, **20 columns** and a failure rate of about **20.45%**. The target is `failed` (1 = failure, 0 = success).

| Feature group                          | Columns                                                                                                                        |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------ |
| **Categorical (5)**                    | `tenant_id`, `file_type`, `protocol`, `source`, `region`                                                                       |
| **Numerical (8)**                      | `size_mb`, `hour_of_day`, `day_of_week`, `concurrent_jobs`, `queue_depth`, `dest_latency_ms`, `chunk_size_mb`, `quota_warning` |
| **Excluded (post-completion leakage)** | `actual_duration_s`, `retry_count`, `partial_bytes_transferred`, `error_code`                                                  |
| **Identifier only**                    | `job_id`                                                                                                                       |

---

## 🧪 Validation Strategy

The primary evaluation is **chronological**: older data trains the model and newer data tests it.

```mermaid
flowchart LR
    A["Model Fit<br/>20,480 rows"] --> B["Calibration<br/>5,120 rows"] --> C["Validation<br/>6,400 rows"] --> D["🔒 Final Holdout<br/>8,000 rows (latest 20%)"]
```

- **Development data:** 32,000 rows (fit, calibration and validation).
- **Final holdout:** reserved and unused, so no performance is claimed on it.
- **Tenant-held-out experiment:** 48 training tenants and 12 held-out tenants, with no overlap.
- **Random split:** included only as a comparison, not as the estimate of future performance.

---

## 🏆 Model Results

### Calibration comparison (chronological validation)

| Model                                   | Calibration |  ROC-AUC ↑ |   PR-AUC ↑ |    Brier ↓ |      ECE ↓ |
| --------------------------------------- | ----------- | ---------: | ---------: | ---------: | ---------: |
| Logistic Regression **(served by API)** | Sigmoid     |     0.6027 |     0.2865 |     0.1610 | **0.0048** |
| Logistic Regression                     | Isotonic    |     0.6013 |     0.2723 |     0.1614 |     0.0070 |
| Tuned LightGBM                          | Sigmoid     | **0.6146** | **0.2866** | **0.1605** |     0.0049 |
| Tuned LightGBM                          | Isotonic    |     0.6133 |     0.2760 | **0.1605** |     0.0055 |
| Dummy baseline                          | Sigmoid     |     0.5000 |     0.2083 |     0.1649 |     0.0058 |

> **Why Logistic Regression is served:** Tuned LightGBM scores slightly higher on ROC-AUC, PR-AUC and Brier. The API keeps Logistic Regression so the tested API, explanation baseline, SHAP `LinearExplainer` and Docker artifact stay consistent. LightGBM remains an evaluated candidate.

### LightGBM tuning (selected by PR-AUC)

| Configuration       |    ROC-AUC |     PR-AUC |      Brier |
| ------------------- | ---------: | ---------: | ---------: |
| Baseline            |     0.6072 |     0.2764 |     0.1622 |
| **Smaller tree ✅** | **0.6160** | **0.2892** | **0.1604** |
| Lower learning rate |     0.6066 |     0.2775 |     0.1619 |
| Larger tree         |     0.5944 |     0.2704 |     0.1645 |

**Selected parameters:** `n_estimators=200`, `learning_rate=0.05`, `num_leaves=15`, `min_child_samples=20`. The final holdout was not used for tuning.

---

## 💰 Cost-Aware Decision Policy

| Outcome        | Cost |
| -------------- | ---: |
| Missed failure |   20 |
| False alarm    |    2 |
| Human review   |    4 |

For a calibrated failure probability `p`:

```text
Alert cost    = 2 × (1 − p)
No-alert cost = 20 × p
Threshold     = 2 / (20 + 2) = 0.0909 (9.09%)
```

```mermaid
flowchart TD
    A["Job Input"] --> B{"Out of distribution?"}
    B -- Yes --> C["👤 REVIEW (-1)"]
    B -- No --> D{"p above 9.09%?"}
    D -- Yes --> E["🚨 ALERT (1)"]
    D -- No --> F["✅ NO_ALERT (0)"]
```

OOD routing to REVIEW is an explicit **safety override**, not a minimum-cost choice: the review cost of 4 is higher than the cheaper of the two automatic actions.

> ⚠️ **Key finding:** the validation alert rate is about **99.9%** for the calibrated models. The supplied 20:2 cost ratio produces a very aggressive alert policy, which should be revisited with real operational costs.

---

## 📈 OOD and Drift Monitoring

The OOD reference is fitted only on model-fitting data. It flags unfamiliar categorical values and numerical values outside the fitting-data range.

Drift is measured offline between fitting data and a later validation population, using the **Population Stability Index (PSI)** and **Kolmogorov-Smirnov (KS)** tests for numerical features.

| PSI value          | Drift level |
| ------------------ | ----------- |
| Below 0.10         | 🟢 LOW      |
| 0.10 to below 0.20 | 🟡 MODERATE |
| 0.20 or above      | 🔴 HIGH     |

These are practical thresholds, not guarantees. SHAP contributions are in log-odds space and are **not causal effects**.

---

## 🚀 Quick Start

```bash
git clone https://github.com/MITHLESH55/IMDX-TransferGuard.git
cd IMDX-TransferGuard
```

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Reproduce the full workflow

```bash
make run             # GNU Make
mingw32-make run     # Windows with MinGW
```

It runs: data audit → LightGBM tuning → candidate training → calibration → reliability diagrams → policy evaluation → SHAP → drift analysis → validation strategy comparison.

Individual modules run with `python -m src.transferguard.MODULE_NAME`. Reports are written to `reports/` and model artifacts to `artifacts/`.

---

## 📄 CSV Prediction

```bash
python -m src.transferguard.predict_csv --input future.csv --output pred.csv
# or
mingw32-make predict INPUT=future.csv OUTPUT=pred.csv
```

|                                | Details                                                                                                              |
| ------------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| **Input (exactly 15 columns)** | `job_id`, `job_start_ts` and the 13 model features                                                                   |
| **Timestamp rule**             | `job_start_ts` must be UTC-convertible and on or after 2026-07-01 00:00 UTC. It is validated, not used as a feature. |
| **Output**                     | `job_id`, `p_fail`, `decision` (1, 0 or -1)                                                                          |

---

## 🔌 API

```bash
python -m uvicorn src.transferguard.api:app --reload
```

| Method | Endpoint         | Purpose                              |
| ------ | ---------------- | ------------------------------------ |
| `GET`  | `/health`        | Health check                         |
| `POST` | `/predict`       | Single-job prediction                |
| `POST` | `/predict/batch` | Batch prediction (up to 10,000 jobs) |
| `GET`  | `/docs`          | Interactive API documentation        |

Inputs are validated with Pydantic and unexpected fields are rejected. Responses include the calibrated probability and the top three feature contributions.

### 🌐 Public API Deployment

The API is publicly deployed on Render:

- **API Base URL:** https://imdx-transferguard.onrender.com
- **Swagger documentation:** https://imdx-transferguard.onrender.com/docs
- **Health check:** https://imdx-transferguard.onrender.com/health

The following live API checks were verified successfully:

- Health endpoint returned `healthy` and `model_loaded: true`.
- Single-job prediction returned HTTP 200.
- Two-job batch prediction returned HTTP 200.
- Invalid input (`hour_of_day = 25`) returned HTTP 422 as expected.

**Deployment note:** The service uses Render's free instance. It may sleep after inactivity, resulting in cold-start delays.

---

## 🐳 Docker

The calibrated Logistic Regression artifact must exist before building the image.

```bash
docker compose build
docker compose up -d
docker compose ps
curl http://localhost:8000/health
docker compose down   # stop
```

Local Docker deployment was verified successfully. The public API is additionally deployed on Render, as documented above.

---

## ✅ Tests and Performance

```bash
python -m pytest -q
```

**Latest verified result: 42 passed.**

| 1,000-row batch benchmark (local, earlier run) | Approx. time |
| ---------------------------------------------- | -----------: |
| In-process TestClient                          |     0.0342 s |
| Docker HTTP                                    |     0.2838 s |

These are local functional measurements, not production load guarantees.

---

## ⚠️ Limitations and Assumptions

- Evaluation uses the supplied synthetic dataset, not live customer data.
- The final chronological holdout remains unused.
- The alert policy is highly aggressive under the supplied costs.
- OOD detection relies on known categories and training ranges, so it cannot catch every unfamiliar scenario.
- Tenant-held-out evaluation routes unseen tenants to REVIEW.
- Drift monitoring is offline; continuous live drift monitoring is not implemented.
- The prediction API is publicly deployed on Render. The free instance may have cold starts.
- SHAP contributions are not causal explanations.
- The review workflow, human feedback and real operating costs need real-world validation.

See [`decisions.md`](decisions.md) and [`assumptions.md`](assumptions.md) for details.

---

## 📁 Repository Structure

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

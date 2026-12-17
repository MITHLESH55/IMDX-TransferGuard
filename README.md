# IMDX TransferGuard

Early-warning machine-learning system for predicting whether an IMDX transfer job will fail using only information available at job start.

## Current status

**Phase 1: dataset audit.** The supplied assignment dataset and data dictionary are in `data/`. The first audit script checks schema, missing values, duplicates, target distribution, timestamp ordering, monthly rates, tenant variation, and post-completion leakage fields.

## Setup (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m src.transferguard.data_audit --input data/train.csv --output reports
```

## Setup (macOS / Linux)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.transferguard.data_audit --input data/train.csv --output reports
```

## Current prediction-time policy

- `job_id` is an identifier, not a model feature.
- Use only columns identified as known at job start in `data/data_dictionary.md`.
- Exclude `actual_duration_s`, `retry_count`, `partial_bytes_transferred`, and `error_code`: they are only available after completion.
- Target: `failed` (1 = failure, 0 = success).

## Important

Do not claim model performance until validation has been run. A random split is not sufficient for this assignment. Temporal validation must sort by `job_start_ts`, and tenant-held-out validation must test generalisation to unseen tenants.

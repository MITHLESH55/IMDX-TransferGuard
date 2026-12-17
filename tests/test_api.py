
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.transferguard.api import app
from src.transferguard.modeling import FEATURE_COLUMNS


@pytest.fixture
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def sample_job():
    df = pd.read_csv("data/train.csv")

    job = json.loads(
        df[FEATURE_COLUMNS].head(1).to_json(orient="records")
    )[0]

    job["job_id"] = "pytest_job_001"

    return job


def test_health_endpoint(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["model_loaded"] is True


def test_single_prediction(client, sample_job):
    response = client.post("/predict", json=sample_job)

    assert response.status_code == 200

    result = response.json()

    assert result["job_id"] == sample_job["job_id"]
    assert 0 <= result["p_fail"] <= 1
    assert result["decision"] in [-1, 0, 1]
    assert result["decision_label"] in [
        "ALERT", "NO_ALERT", "REVIEW"
    ]

    assert len(result["reasons"]) == 3

    for reason in result["reasons"]:
        assert reason["feature"]
        assert isinstance(
            reason["contribution_log_odds"],
            (int, float),
        )
        assert reason["effect"] in [
            "increases_risk",
            "decreases_risk",
            "neutral",
        ]

    assert result["model_version"] == (
        "logistic_regression-sigmoid-v1"
    )


def test_unknown_tenant_returns_review(client, sample_job):
    sample_job["tenant_id"] = "UNKNOWN_TENANT_999"

    response = client.post("/predict", json=sample_job)

    assert response.status_code == 200

    result = response.json()

    assert result["is_ood"] is True
    assert result["decision"] == -1
    assert result["decision_label"] == "REVIEW"


def test_invalid_input_returns_422(client, sample_job):
    sample_job["size_mb"] = -100

    response = client.post("/predict", json=sample_job)

    assert response.status_code == 422


def test_batch_prediction(client):
    df = pd.read_csv("data/train.csv")

    jobs = json.loads(
        df[FEATURE_COLUMNS].head(5).to_json(orient="records")
    )

    for index, job in enumerate(jobs):
        job["job_id"] = f"batch_test_{index}"

    response = client.post(
        "/predict/batch",
        json={"jobs": jobs},
    )

    assert response.status_code == 200

    result = response.json()

    assert result["total_jobs"] == 5
    assert len(result["predictions"]) == 5

    for prediction in result["predictions"]:
        assert len(prediction["reasons"]) == 3
        assert prediction["model_version"] == (
            "logistic_regression-sigmoid-v1"
        )


def test_extra_input_field_is_rejected(client, sample_job):
    sample_job["actual_duration_s"] = 120

    response = client.post("/predict", json=sample_job)

    assert response.status_code == 422

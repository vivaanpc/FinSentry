"""Pytest suite for FinSentry preprocessing, SHAP inference, and FastAPI endpoints."""

from __future__ import annotations

import io
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app import app
from backend.predict import load_artifacts, predict_transaction
from backend.preprocess import (
    ENGINEERED_NUMERIC_FEATURES,
    MERCHANT_CATEGORIES,
    RAW_FEATURE_COLUMNS,
    build_preprocessor,
    engineer_features,
)

LEGIT_TX = {
    "amount": 48.50,
    "tx_velocity_1h": 1,
    "tx_velocity_24h": 2,
    "distance_from_home_km": 2.4,
    "time_since_last_tx_min": 320.0,
    "account_age_days": 840,
    "device_trust_score": 0.94,
    "hour_of_day": 14,
    "merchant_category": "grocery",
    "card_present": True,
    "ip_country_mismatch": False,
    "is_new_device": False,
    "failed_pin_attempts_24h": 0,
}

FRAUD_TX = {
    "amount": 4650.00,
    "tx_velocity_1h": 7,
    "tx_velocity_24h": 10,
    "distance_from_home_km": 5400.0,
    "time_since_last_tx_min": 1.2,
    "account_age_days": 12,
    "device_trust_score": 0.19,
    "hour_of_day": 2,
    "merchant_category": "crypto_exchange",
    "card_present": False,
    "ip_country_mismatch": True,
    "is_new_device": True,
    "failed_pin_attempts_24h": 3,
}


def test_preprocessing_shape_and_edge_cases():
    """Verify deterministic feature engineering and ColumnTransformer handling of zeros/unseen categories."""
    zero_tx = {
        "amount": 0.0,
        "tx_velocity_1h": 0,
        "tx_velocity_24h": 0,
        "distance_from_home_km": 0.0,
        "time_since_last_tx_min": 0.0,
        "account_age_days": 0,
        "device_trust_score": 0.0,
        "hour_of_day": 0,
        "merchant_category": "unseen_boutique_category",
        "card_present": False,
        "ip_country_mismatch": False,
        "is_new_device": False,
        "failed_pin_attempts_24h": 0,
    }

    eng = engineer_features([LEGIT_TX, zero_tx])
    assert eng.shape == (2, len(ENGINEERED_NUMERIC_FEATURES) + 1)
    assert np.isclose(eng.loc[1, "amount_log"], 0.0)
    assert np.isclose(eng.loc[1, "velocity_ratio"], 0.0)
    assert eng.loc[1, "is_night_tx"] == 1
    assert eng.loc[0, "is_night_tx"] == 0

    preprocessor = build_preprocessor()
    preprocessor.fit(engineer_features([LEGIT_TX, FRAUD_TX]))
    transformed = preprocessor.transform(eng)

    expected_cols = len(ENGINEERED_NUMERIC_FEATURES) + len(MERCHANT_CATEGORIES)
    assert transformed.shape == (2, expected_cols)
    assert np.all(np.isfinite(transformed))
    # Unseen category row should produce an all-zero one-hot tail
    assert np.allclose(transformed[1, len(ENGINEERED_NUMERIC_FEATURES) :], 0.0)


def test_predict_transaction_schema_shap_and_sanity():
    """Verify predict_transaction output structure, SHAP aggregation, and fraud vs legit ordering."""
    arts = load_artifacts()
    legit_res = predict_transaction(LEGIT_TX, artifacts=arts)
    fraud_res = predict_transaction(FRAUD_TX, artifacts=arts)

    for res in (legit_res, fraud_res):
        assert 0.0 <= res["fraud_probability"] <= 1.0
        assert 0.0 <= res["risk_score"] <= 100.0
        assert res["risk_tier"] in {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
        assert res["recommended_action"] in {"APPROVE", "STEP_UP_2FA", "BLOCK"}
        assert len(res["top_risk_factors"]) == 5

        impacts = [abs(f["shap_impact"]) for f in res["top_risk_factors"]]
        assert impacts == sorted(impacts, reverse=True)

        for factor in res["top_risk_factors"]:
            assert factor["feature"] in RAW_FEATURE_COLUMNS
            expected_dir = "increases_risk" if factor["shap_impact"] >= 0.0 else "decreases_risk"
            assert factor["direction"] == expected_dir
            assert len(factor["explanation"]) > 5

    assert fraud_res["fraud_probability"] > legit_res["fraud_probability"]
    assert fraud_res["is_fraud"] is True
    assert legit_res["is_fraud"] is False
    assert fraud_res["recommended_action"] == "BLOCK"
    assert legit_res["recommended_action"] == "APPROVE"


def test_api_endpoints_end_to_end():
    """Verify FastAPI /health, /metrics, /predict (valid + 422), /predict/batch, and CSV upload."""
    with TestClient(app) as client:
        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert "FinSentry" in root_resp.json()["service"]

        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "healthy"
        assert health_data["model_loaded"] is True

        metrics_resp = client.get("/metrics")
        assert metrics_resp.status_code == 200
        metrics_data = metrics_resp.json()
        assert "test_metrics" in metrics_data
        assert metrics_data["test_metrics"]["roc_auc"] > 0.85

        # Valid single prediction
        pred_resp = client.post("/predict", json=FRAUD_TX)
        assert pred_resp.status_code == 200
        pred_data = pred_resp.json()
        assert pred_data["is_fraud"] is True
        assert pred_data["risk_tier"] in {"HIGH", "CRITICAL"}
        assert len(pred_data["top_risk_factors"]) == 5

        # Invalid payload -> 422 validation error
        invalid_tx = dict(LEGIT_TX, amount=-25.0, hour_of_day=29, merchant_category="invalid_cat")
        bad_resp = client.post("/predict", json=invalid_tx)
        assert bad_resp.status_code == 422

        # Batch JSON array
        batch_resp = client.post("/predict/batch", json=[LEGIT_TX, FRAUD_TX])
        assert batch_resp.status_code == 200
        batch_data = batch_resp.json()
        assert batch_data["total"] == 2
        assert batch_data["flagged_count"] == 1
        assert len(batch_data["predictions"]) == 2

        # Empty batch -> 422
        empty_batch = client.post("/predict/batch", json=[])
        assert empty_batch.status_code == 422

        # Batch CSV upload
        headers = ",".join(RAW_FEATURE_COLUMNS)
        row1 = ",".join(str(LEGIT_TX[c]) for c in RAW_FEATURE_COLUMNS)
        row2 = ",".join(str(FRAUD_TX[c]) for c in RAW_FEATURE_COLUMNS)
        csv_bytes = f"{headers}\n{row1}\n{row2}\n".encode("utf-8")

        csv_resp = client.post(
            "/predict/batch-csv",
            files={"file": ("test_batch.csv", io.BytesIO(csv_bytes), "text/csv")},
        )
        assert csv_resp.status_code == 200
        csv_data = csv_resp.json()
        assert csv_data["total"] == 2
        assert csv_data["flagged_count"] == 1

"""Cached model, preprocessor, and SHAP TreeExplainer inference engine."""

from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import numpy as np
import shap

from backend.preprocess import (
    FEATURE_DISPLAY_NAMES,
    RAW_FEATURE_COLUMNS,
    engineer_features,
    map_transformed_feature_to_raw,
)

MODELS_DIR = Path(__file__).resolve().parent / "models"


@dataclass
class ModelArtifacts:
    preprocessor: Any
    model: Any
    explainer: shap.TreeExplainer
    metadata: dict[str, Any]
    transformed_features: list[str]
    raw_projection_matrix: np.ndarray  # shape: (n_transformed, n_raw)


_ARTIFACTS: ModelArtifacts | None = None
_LOCK = threading.Lock()


def _build_raw_projection_matrix(transformed_features: list[str]) -> np.ndarray:
    """Precompute linear projection from transformed columns back to raw features."""
    raw_idx = {name: idx for idx, name in enumerate(RAW_FEATURE_COLUMNS)}
    matrix = np.zeros((len(transformed_features), len(RAW_FEATURE_COLUMNS)), dtype=np.float64)
    for col_idx, trans_name in enumerate(transformed_features):
        weights = map_transformed_feature_to_raw(trans_name)
        for raw_name, weight in weights.items():
            matrix[col_idx, raw_idx[raw_name]] += weight
    return matrix


def _create_tree_explainer(model: Any) -> shap.TreeExplainer:
    """Initialize TreeExplainer with compatibility fallback for XGBoost JSON base_score."""
    try:
        return shap.TreeExplainer(model)
    except Exception:
        booster = model.get_booster()
        return shap.TreeExplainer(booster)


def load_artifacts(models_dir: Path = MODELS_DIR, force_reload: bool = False) -> ModelArtifacts:
    """Load and cache preprocessor, XGBoost model, metadata, and SHAP TreeExplainer."""
    global _ARTIFACTS
    if _ARTIFACTS is not None and not force_reload:
        return _ARTIFACTS

    with _LOCK:
        if _ARTIFACTS is not None and not force_reload:
            return _ARTIFACTS

        preprocessor_path = models_dir / "preprocessor.joblib"
        model_path = models_dir / "fraud_model.joblib"
        metadata_path = models_dir / "model_metadata.json"

        if not (preprocessor_path.exists() and model_path.exists() and metadata_path.exists()):
            raise FileNotFoundError(
                f"Model artifacts missing in {models_dir}. Run `python training/train.py` first."
            )

        preprocessor = joblib.load(preprocessor_path)
        model = joblib.load(model_path)
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)

        transformed_features = list(preprocessor.get_feature_names_out())
        projection_matrix = _build_raw_projection_matrix(transformed_features)
        explainer = _create_tree_explainer(model)

        _ARTIFACTS = ModelArtifacts(
            preprocessor=preprocessor,
            model=model,
            explainer=explainer,
            metadata=metadata,
            transformed_features=transformed_features,
            raw_projection_matrix=projection_matrix,
        )
        return _ARTIFACTS


def warmup_model() -> ModelArtifacts:
    """Pre-load artifacts and run a dummy SHAP pass so first live request is < 25ms."""
    artifacts = load_artifacts()
    dummy = {
        "amount": 45.0,
        "tx_velocity_1h": 1,
        "tx_velocity_24h": 2,
        "distance_from_home_km": 3.0,
        "time_since_last_tx_min": 180.0,
        "account_age_days": 500,
        "device_trust_score": 0.9,
        "hour_of_day": 14,
        "merchant_category": "grocery",
        "card_present": True,
        "ip_country_mismatch": False,
        "is_new_device": False,
        "failed_pin_attempts_24h": 0,
    }
    predict_transaction(dummy, artifacts=artifacts)
    return artifacts


def get_model_metadata() -> dict[str, Any]:
    """Return loaded model metadata dictionary."""
    return load_artifacts().metadata


def _determine_risk_tier(prob: float) -> str:
    if prob < 0.25:
        return "LOW"
    if prob < 0.55:
        return "MEDIUM"
    if prob < 0.80:
        return "HIGH"
    return "CRITICAL"


def _determine_recommended_action(prob: float, is_fraud: bool) -> str:
    if prob >= 0.80 or (is_fraud and prob >= 0.55):
        return "BLOCK"
    if prob >= 0.25 or is_fraud:
        return "STEP_UP_2FA"
    return "APPROVE"


def _format_value(feature: str, raw_val: Any) -> Any:
    if feature in {"card_present", "ip_country_mismatch", "is_new_device"}:
        return bool(int(raw_val)) if isinstance(raw_val, (int, np.integer, float)) else bool(raw_val)
    if feature in {"tx_velocity_1h", "tx_velocity_24h", "account_age_days", "hour_of_day", "failed_pin_attempts_24h"}:
        return int(raw_val)
    if feature == "merchant_category":
        return str(raw_val)
    return round(float(raw_val), 3) if feature == "device_trust_score" else round(float(raw_val), 2)


def _human_explanation(feature: str, value: Any, shap_impact: float) -> str:
    increases = shap_impact >= 0.0
    magnitude = "significantly " if abs(shap_impact) >= 0.8 else ""

    if feature == "ip_country_mismatch":
        return (
            f"IP country mismatch {magnitude}increases fraud risk"
            if value
            else "Matching IP and billing country reduces fraud risk"
        )
    if feature == "is_new_device":
        return (
            f"Unrecognized new device {magnitude}increases account-takeover risk"
            if value
            else "Recognized trusted device lowers risk"
        )
    if feature == "card_present":
        return (
            "Physical card-present verification strongly lowers risk"
            if value and not increases
            else f"Card-not-present channel {magnitude}increases fraud exposure"
        )
    if feature == "amount":
        return (
            f"Transaction amount (${float(value):,.2f}) {magnitude}increases risk"
            if increases
            else f"Modest transaction amount (${float(value):,.2f}) aligns with normal spend"
        )
    if feature == "device_trust_score":
        return (
            f"Low device trust score ({float(value):.2f}) {magnitude}elevates risk"
            if increases
            else f"High device trust score ({float(value):.2f}) mitigates fraud risk"
        )
    if feature == "tx_velocity_1h":
        return (
            f"Rapid 1h burst ({value} tx/hr) {magnitude}signals automated or stolen-card velocity"
            if increases
            else f"Normal 1h transaction velocity ({value} tx/hr) lowers risk"
        )
    if feature == "tx_velocity_24h":
        return (
            f"Elevated 24h velocity ({value} tx) {magnitude}increases risk"
            if increases
            else f"Consistent 24h velocity ({value} tx) supports legitimate pattern"
        )
    if feature == "failed_pin_attempts_24h":
        if increases:
            return f"{value} failed PIN attempt(s) in 24h {magnitude}indicates credential probing"
        if int(value) == 0:
            return "Zero recent failed PIN attempts reduces risk"
        return f"Limited failed PIN count ({value} in 24h) lowers severe probing risk"
    if feature == "account_age_days":
        return (
            f"Young account age ({value} days) {magnitude}increases risk"
            if increases
            else f"Established account tenure ({value} days) lowers fraud risk"
        )
    if feature == "merchant_category":
        cat_label = str(value).replace("_", " ")
        return (
            f"Merchant category '{cat_label}' carries elevated chargeback/fraud exposure"
            if increases
            else f"Merchant category '{cat_label}' has lower historical fraud risk"
        )
    if feature == "distance_from_home_km":
        return (
            f"Large distance from home ({float(value):,.1f} km) {magnitude}increases anomaly risk"
            if increases
            else f"Close proximity to home ({float(value):,.1f} km) lowers risk"
        )
    if feature == "hour_of_day":
        return (
            f"Off-peak / late-night hour ({value:02d}:00) {magnitude}increases risk"
            if increases
            else f"Daytime transaction hour ({value:02d}:00) aligns with normal activity"
        )
    if feature == "time_since_last_tx_min":
        return (
            f"Short interval since prior tx ({float(value):.1f} min) {magnitude}increases burst risk"
            if increases
            else f"Normal cadence since last tx ({float(value):.1f} min) reduces risk"
        )

    label = FEATURE_DISPLAY_NAMES.get(feature, feature)
    return f"{label} {'increases' if increases else 'decreases'} fraud risk"


def _build_top_risk_factors(
    raw_record: Mapping[str, Any],
    raw_shap_row: np.ndarray,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    order = np.argsort(-np.abs(raw_shap_row))[:top_k]
    factors: list[dict[str, Any]] = []
    for idx in order:
        feature = RAW_FEATURE_COLUMNS[int(idx)]
        impact = float(raw_shap_row[int(idx)])
        formatted_val = _format_value(feature, raw_record[feature])
        factors.append(
            {
                "feature": feature,
                "label": FEATURE_DISPLAY_NAMES[feature],
                "value": formatted_val,
                "shap_impact": round(impact, 4),
                "direction": "increases_risk" if impact >= 0.0 else "decreases_risk",
                "explanation": _human_explanation(feature, formatted_val, impact),
            }
        )
    return factors


def _extract_shap_matrix(explainer: shap.TreeExplainer, X_transformed: np.ndarray) -> np.ndarray:
    shap_values = explainer.shap_values(X_transformed)
    if isinstance(shap_values, list):
        shap_arr = np.asarray(shap_values[-1], dtype=np.float64)
    else:
        shap_arr = np.asarray(shap_values, dtype=np.float64)
    if shap_arr.ndim == 3:
        shap_arr = shap_arr[:, :, -1]
    if shap_arr.ndim == 1:
        shap_arr = shap_arr.reshape(1, -1)
    return shap_arr


def predict_batch(
    transactions: Sequence[Mapping[str, Any]],
    artifacts: ModelArtifacts | None = None,
) -> list[dict[str, Any]]:
    """Score a batch of transactions with aggregated SHAP explanations."""
    if not transactions:
        return []

    arts = artifacts or load_artifacts()
    threshold = float(arts.metadata["optimal_threshold"])

    t0 = time.perf_counter()
    eng_df = engineer_features(transactions)
    X_transformed = arts.preprocessor.transform(eng_df)
    probs = arts.model.predict_proba(X_transformed)[:, 1]
    shap_matrix = _extract_shap_matrix(arts.explainer, X_transformed)
    raw_shap_matrix = shap_matrix @ arts.raw_projection_matrix
    total_ms = (time.perf_counter() - t0) * 1000.0
    per_tx_ms = round(total_ms / len(transactions), 3)

    results: list[dict[str, Any]] = []
    for i, record in enumerate(transactions):
        prob = float(np.clip(probs[i], 0.0, 1.0))
        is_fraud = bool(prob >= threshold)
        results.append(
            {
                "fraud_probability": round(prob, 4),
                "risk_score": round(prob * 100.0, 1),
                "is_fraud": is_fraud,
                "risk_tier": _determine_risk_tier(prob),
                "recommended_action": _determine_recommended_action(prob, is_fraud),
                "threshold_used": round(threshold, 4),
                "top_risk_factors": _build_top_risk_factors(record, raw_shap_matrix[i], top_k=5),
                "inference_time_ms": per_tx_ms,
            }
        )

    return results


def predict_transaction(
    transaction: Mapping[str, Any],
    artifacts: ModelArtifacts | None = None,
) -> dict[str, Any]:
    """Score a single transaction and return probability, tier, action, and top 5 SHAP factors."""
    return predict_batch([transaction], artifacts=artifacts)[0]

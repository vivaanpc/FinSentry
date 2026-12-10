"""Pydantic v2 request and response schemas for FinSentry API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

MerchantCategory = Literal[
    "grocery",
    "electronics",
    "travel",
    "crypto_exchange",
    "gaming",
    "luxury_retail",
    "utilities",
    "food_delivery",
]

RiskTier = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
RecommendedAction = Literal["APPROVE", "STEP_UP_2FA", "BLOCK"]
ImpactDirection = Literal["increases_risk", "decreases_risk"]


class TransactionInput(BaseModel):
    """Single financial transaction payload for real-time fraud scoring."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "amount": 3850.0,
                "tx_velocity_1h": 6,
                "tx_velocity_24h": 9,
                "distance_from_home_km": 4200.0,
                "time_since_last_tx_min": 1.4,
                "account_age_days": 14,
                "device_trust_score": 0.22,
                "hour_of_day": 2,
                "merchant_category": "crypto_exchange",
                "card_present": False,
                "ip_country_mismatch": True,
                "is_new_device": True,
                "failed_pin_attempts_24h": 3,
            }
        }
    )

    amount: float = Field(..., ge=0.01, le=500000.0, description="Transaction amount in USD")
    tx_velocity_1h: int = Field(..., ge=0, le=500, description="Transactions by user in the last 1 hour")
    tx_velocity_24h: int = Field(..., ge=0, le=2000, description="Transactions by user in the last 24 hours")
    distance_from_home_km: float = Field(
        ..., ge=0.0, le=25000.0, description="Distance from cardholder billing location in km"
    )
    time_since_last_tx_min: float = Field(
        ..., ge=0.0, le=525600.0, description="Minutes elapsed since previous transaction"
    )
    account_age_days: int = Field(..., ge=0, le=36500, description="Age of cardholder account in days")
    device_trust_score: float = Field(..., ge=0.0, le=1.0, description="Device reputation score from 0.0 to 1.0")
    hour_of_day: int = Field(..., ge=0, le=23, description="Transaction hour of day (0-23)")
    merchant_category: MerchantCategory = Field(..., description="Merchant category code")
    card_present: bool = Field(..., description="Whether physical card was present at terminal")
    ip_country_mismatch: bool = Field(..., description="Whether IP geolocation differs from billing country")
    is_new_device: bool = Field(..., description="Whether transaction originates from an unrecognized device")
    failed_pin_attempts_24h: int = Field(..., ge=0, le=50, description="Failed PIN/auth attempts in past 24 hours")


class RiskFactor(BaseModel):
    """Aggregated SHAP attribution for a single human-readable input feature."""

    feature: str = Field(..., description="Raw input feature name")
    label: str = Field(..., description="Human-readable feature display name")
    value: Any = Field(..., description="Observed transaction value for this feature")
    shap_impact: float = Field(..., description="Signed log-odds SHAP contribution")
    direction: ImpactDirection = Field(..., description="Whether factor increases or decreases fraud risk")
    explanation: str = Field(..., description="Plain-English reason for this factor's contribution")


class PredictionResponse(BaseModel):
    """Single-transaction risk score, decision tier, and SHAP explainability payload."""

    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    risk_score: float = Field(..., ge=0.0, le=100.0)
    is_fraud: bool
    risk_tier: RiskTier
    recommended_action: RecommendedAction
    threshold_used: float
    top_risk_factors: list[RiskFactor]
    inference_time_ms: float


class BatchPredictionRequest(BaseModel):
    """Wrapper object format accepted by POST /predict/batch."""

    transactions: list[TransactionInput] = Field(..., min_length=1, max_length=500)


class BatchPredictionResponse(BaseModel):
    """Aggregate batch summary and per-transaction risk predictions."""

    total: int
    flagged_count: int
    avg_risk_score: float
    processing_time_ms: float
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    """Service liveness and model readiness status."""

    status: str
    model_loaded: bool
    model_version: str | None = None
    optimal_threshold: float | None = None

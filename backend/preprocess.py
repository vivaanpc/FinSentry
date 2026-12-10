"""Shared deterministic feature engineering and preprocessing for FinSentry.

Used identically during training and online inference to eliminate train/serve skew.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

RAW_FEATURE_COLUMNS: list[str] = [
    "amount",
    "tx_velocity_1h",
    "tx_velocity_24h",
    "distance_from_home_km",
    "time_since_last_tx_min",
    "account_age_days",
    "device_trust_score",
    "hour_of_day",
    "merchant_category",
    "card_present",
    "ip_country_mismatch",
    "is_new_device",
    "failed_pin_attempts_24h",
]

MERCHANT_CATEGORIES: list[str] = [
    "grocery",
    "electronics",
    "travel",
    "crypto_exchange",
    "gaming",
    "luxury_retail",
    "utilities",
    "food_delivery",
]

HIGH_RISK_MERCHANTS: frozenset[str] = frozenset(
    {"crypto_exchange", "electronics", "luxury_retail", "gaming"}
)

ENGINEERED_NUMERIC_FEATURES: list[str] = [
    "amount",
    "amount_log",
    "tx_velocity_1h",
    "tx_velocity_24h",
    "velocity_ratio",
    "distance_from_home_km",
    "distance_log",
    "time_since_last_tx_min",
    "rapid_repeat_tx",
    "account_age_days",
    "device_trust_score",
    "hour_of_day",
    "is_night_tx",
    "high_risk_merchant",
    "card_present",
    "ip_country_mismatch",
    "is_new_device",
    "failed_pin_attempts_24h",
]

CATEGORICAL_FEATURES: list[str] = ["merchant_category"]

FEATURE_DISPLAY_NAMES: dict[str, str] = {
    "amount": "Transaction Amount (USD)",
    "tx_velocity_1h": "1h Transaction Velocity",
    "tx_velocity_24h": "24h Transaction Velocity",
    "distance_from_home_km": "Distance From Home (km)",
    "time_since_last_tx_min": "Time Since Last Tx (min)",
    "account_age_days": "Account Age (days)",
    "device_trust_score": "Device Trust Score",
    "hour_of_day": "Hour of Day",
    "merchant_category": "Merchant Category",
    "card_present": "Card Present",
    "ip_country_mismatch": "IP Country Mismatch",
    "is_new_device": "New Device Flag",
    "failed_pin_attempts_24h": "Failed PIN Attempts (24h)",
}

# Maps each engineered/transformed feature back to its source raw input feature(s)
# with weights summing to 1.0 so SHAP additivity is strictly preserved.
ENGINEERED_TO_RAW_WEIGHTS: dict[str, dict[str, float]] = {
    "amount": {"amount": 1.0},
    "amount_log": {"amount": 1.0},
    "tx_velocity_1h": {"tx_velocity_1h": 1.0},
    "tx_velocity_24h": {"tx_velocity_24h": 1.0},
    "velocity_ratio": {"tx_velocity_1h": 0.5, "tx_velocity_24h": 0.5},
    "distance_from_home_km": {"distance_from_home_km": 1.0},
    "distance_log": {"distance_from_home_km": 1.0},
    "time_since_last_tx_min": {"time_since_last_tx_min": 1.0},
    "rapid_repeat_tx": {"time_since_last_tx_min": 1.0},
    "account_age_days": {"account_age_days": 1.0},
    "device_trust_score": {"device_trust_score": 1.0},
    "hour_of_day": {"hour_of_day": 1.0},
    "is_night_tx": {"hour_of_day": 1.0},
    "high_risk_merchant": {"merchant_category": 1.0},
    "card_present": {"card_present": 1.0},
    "ip_country_mismatch": {"ip_country_mismatch": 1.0},
    "is_new_device": {"is_new_device": 1.0},
    "failed_pin_attempts_24h": {"failed_pin_attempts_24h": 1.0},
}


def _to_binary_series(series: pd.Series) -> pd.Series:
    """Coerce bool / numeric / string flag values into deterministic 0/1 integers."""
    if pd.api.types.is_bool_dtype(series):
        return series.astype(int)
    if pd.api.types.is_numeric_dtype(series):
        return (series.fillna(0).astype(float) != 0).astype(int)
    mapped = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map({"true": 1, "1": 1, "yes": 1, "false": 0, "0": 0, "no": 0})
    )
    return mapped.fillna(0).astype(int)


def records_to_dataframe(records: Sequence[Mapping[str, Any]] | pd.DataFrame) -> pd.DataFrame:
    """Normalize input record(s) or DataFrame into a typed DataFrame of raw features."""
    if isinstance(records, pd.DataFrame):
        df = records.copy()
    else:
        df = pd.DataFrame(list(records))

    missing = [col for col in RAW_FEATURE_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required transaction columns: {missing}")

    df = df[RAW_FEATURE_COLUMNS].copy()
    df["amount"] = pd.to_numeric(df["amount"], errors="raise").astype(float)
    df["tx_velocity_1h"] = pd.to_numeric(df["tx_velocity_1h"], errors="raise").astype(int)
    df["tx_velocity_24h"] = pd.to_numeric(df["tx_velocity_24h"], errors="raise").astype(int)
    df["distance_from_home_km"] = pd.to_numeric(df["distance_from_home_km"], errors="raise").astype(float)
    df["time_since_last_tx_min"] = pd.to_numeric(df["time_since_last_tx_min"], errors="raise").astype(float)
    df["account_age_days"] = pd.to_numeric(df["account_age_days"], errors="raise").astype(int)
    df["device_trust_score"] = pd.to_numeric(df["device_trust_score"], errors="raise").astype(float)
    df["hour_of_day"] = pd.to_numeric(df["hour_of_day"], errors="raise").astype(int)
    df["merchant_category"] = df["merchant_category"].astype(str).str.strip().str.lower()
    df["card_present"] = _to_binary_series(df["card_present"])
    df["ip_country_mismatch"] = _to_binary_series(df["ip_country_mismatch"])
    df["is_new_device"] = _to_binary_series(df["is_new_device"])
    df["failed_pin_attempts_24h"] = pd.to_numeric(df["failed_pin_attempts_24h"], errors="raise").astype(int)
    return df


def engineer_features(records: Sequence[Mapping[str, Any]] | pd.DataFrame) -> pd.DataFrame:
    """Compute deterministic domain features from raw transaction inputs."""
    df = records_to_dataframe(records)

    amount_clipped = np.clip(df["amount"].to_numpy(dtype=float), 0.0, None)
    distance_clipped = np.clip(df["distance_from_home_km"].to_numpy(dtype=float), 0.0, None)
    vel_1h = np.clip(df["tx_velocity_1h"].to_numpy(dtype=float), 0.0, None)
    vel_24h = np.clip(df["tx_velocity_24h"].to_numpy(dtype=float), 0.0, None)
    hours = df["hour_of_day"].to_numpy(dtype=int)
    last_tx = np.clip(df["time_since_last_tx_min"].to_numpy(dtype=float), 0.0, None)

    df["amount_log"] = np.log1p(amount_clipped)
    df["velocity_ratio"] = vel_1h / (vel_24h + 1.0)
    df["distance_log"] = np.log1p(distance_clipped)
    df["rapid_repeat_tx"] = (last_tx < 5.0).astype(int)
    df["is_night_tx"] = ((hours < 6) | (hours >= 23)).astype(int)
    df["high_risk_merchant"] = df["merchant_category"].isin(HIGH_RISK_MERCHANTS).astype(int)

    ordered_cols = ENGINEERED_NUMERIC_FEATURES + CATEGORICAL_FEATURES
    return df[ordered_cols]


def build_preprocessor() -> ColumnTransformer:
    """Create the unfitted sklearn ColumnTransformer for FinSentry."""
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", ENGINEERED_NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(
                    categories=[MERCHANT_CATEGORIES],
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float64,
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def map_transformed_feature_to_raw(transformed_name: str) -> dict[str, float]:
    """Map an output column name from the preprocessor back to raw feature weight(s)."""
    if transformed_name in ENGINEERED_TO_RAW_WEIGHTS:
        return ENGINEERED_TO_RAW_WEIGHTS[transformed_name]
    if transformed_name.startswith("merchant_category_"):
        return {"merchant_category": 1.0}
    raise KeyError(f"Unrecognized transformed feature name: {transformed_name}")

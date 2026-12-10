from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd

from backend.preprocess import MERCHANT_CATEGORIES, RAW_FEATURE_COLUMNS

DATA_DIR = Path(__file__).resolve().parent / "data"
OUTPUT_PATH = DATA_DIR / "transactions.csv"

MERCHANT_PROBS = np.array([0.24, 0.14, 0.12, 0.06, 0.10, 0.08, 0.12, 0.14])


# Numerically safe logistic sigmoid for converting log-odds into probabilities.
def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


# Build a deterministic synthetic dataset of card-not-present and retail transactions (~2.5% fraud).
def generate_transactions(n_samples: int = 50_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    account_age_days = np.clip(
        rng.gamma(shape=1.8, scale=280.0, size=n_samples).astype(int),
        1,
        3650,
    )

    merchant_category = rng.choice(MERCHANT_CATEGORIES, size=n_samples, p=MERCHANT_PROBS)

    cat_scale = np.ones(n_samples, dtype=float)
    cat_scale[merchant_category == "grocery"] = 0.75
    cat_scale[merchant_category == "food_delivery"] = 0.55
    cat_scale[merchant_category == "utilities"] = 1.15
    cat_scale[merchant_category == "gaming"] = 0.85
    cat_scale[merchant_category == "electronics"] = 2.40
    cat_scale[merchant_category == "travel"] = 2.80
    cat_scale[merchant_category == "luxury_retail"] = 3.60
    cat_scale[merchant_category == "crypto_exchange"] = 3.20

    raw_amount = rng.lognormal(mean=4.0, sigma=1.15, size=n_samples) * cat_scale
    amount = np.round(np.clip(raw_amount, 1.0, 15000.0), 2)

    hour_weights = np.array(
        [
            0.015, 0.010, 0.008, 0.007, 0.008, 0.014,
            0.028, 0.045, 0.058, 0.065, 0.068, 0.070,
            0.072, 0.070, 0.068, 0.066, 0.065, 0.068,
            0.070, 0.066, 0.054, 0.038, 0.025, 0.018,
        ]
    )
    hour_weights /= hour_weights.sum()
    hour_of_day = rng.choice(np.arange(24), size=n_samples, p=hour_weights)

    cp_prob = np.full(n_samples, 0.35)
    cp_prob[merchant_category == "grocery"] = 0.72
    cp_prob[merchant_category == "luxury_retail"] = 0.45
    cp_prob[merchant_category == "crypto_exchange"] = 0.02
    cp_prob[merchant_category == "gaming"] = 0.05
    cp_prob[merchant_category == "food_delivery"] = 0.08
    cp_prob[merchant_category == "utilities"] = 0.05
    card_present = (rng.random(n_samples) < cp_prob).astype(int)

    device_trust_score = np.round(
        np.where(
            rng.random(n_samples) < 0.88,
            rng.beta(a=8.0, b=1.8, size=n_samples),
            rng.beta(a=1.6, b=4.5, size=n_samples),
        ),
        3,
    )

    new_dev_prob = np.clip(0.05 + 0.35 * (1.0 - device_trust_score) + 0.12 * (account_age_days < 30), 0.02, 0.85)
    is_new_device = (rng.random(n_samples) < new_dev_prob).astype(int)

    ip_mismatch_prob = np.where(
        card_present == 1,
        0.015,
        np.clip(0.03 + 0.16 * is_new_device + 0.12 * (1.0 - device_trust_score), 0.02, 0.65),
    )
    ip_country_mismatch = (rng.random(n_samples) < ip_mismatch_prob).astype(int)

    tx_velocity_1h = rng.poisson(lam=0.55, size=n_samples)
    burst_mask = rng.random(n_samples) < 0.045
    tx_velocity_1h[burst_mask] += rng.integers(2, 10, size=burst_mask.sum())
    tx_velocity_1h = np.clip(tx_velocity_1h, 0, 25)

    extra_24h = rng.poisson(lam=1.8, size=n_samples)
    tx_velocity_24h = np.clip(tx_velocity_1h + extra_24h, 0, 60)

    time_since_last_tx_min = np.where(
        tx_velocity_1h >= 3,
        rng.exponential(scale=8.0, size=n_samples),
        rng.exponential(scale=420.0, size=n_samples),
    )
    time_since_last_tx_min = np.round(np.clip(time_since_last_tx_min, 0.2, 20000.0), 1)

    dist_base = np.where(
        merchant_category == "travel",
        rng.exponential(scale=350.0, size=n_samples),
        rng.exponential(scale=18.0, size=n_samples),
    )
    dist_jump = np.where(ip_country_mismatch == 1, rng.uniform(400.0, 8500.0, size=n_samples), 0.0)
    distance_from_home_km = np.round(np.clip(dist_base + dist_jump, 0.0, 18000.0), 1)

    pin_base = np.where(
        rng.random(n_samples) < 0.93,
        0,
        rng.integers(1, 6, size=n_samples),
    )
    extra_pin = np.where((is_new_device == 1) & (rng.random(n_samples) < 0.14), rng.integers(1, 5, size=n_samples), 0)
    failed_pin_attempts_24h = np.clip(pin_base + extra_pin, 0, 10)

    # Combine realistic fraud signals (account takeover, bursts, PIN probing) with protective cardholder habits.
    is_night = ((hour_of_day < 6) | (hour_of_day >= 23)).astype(float)
    is_crypto_or_elec = np.isin(merchant_category, ["crypto_exchange", "electronics"]).astype(float)
    is_high_risk_cat = np.isin(merchant_category, ["crypto_exchange", "electronics", "luxury_retail", "gaming"]).astype(float)
    log_amt = np.log1p(amount)
    high_amt = (amount > 900.0).astype(float)
    very_high_amt = (amount > 2800.0).astype(float)
    new_account = (account_age_days < 60).astype(float)
    low_trust = np.clip(0.58 - device_trust_score, 0.0, 0.58) / 0.58

    logit = np.full(n_samples, -6.90, dtype=float)

    logit += 4.6 * (high_amt * ip_country_mismatch * is_new_device * (1 - card_present))
    logit += 2.3 * (ip_country_mismatch * (1 - card_present) * is_high_risk_cat)
    logit += 1.6 * (is_new_device * high_amt * (1 - card_present))

    logit += 4.2 * ((tx_velocity_1h >= 4).astype(float) * is_crypto_or_elec)
    logit += 0.70 * np.clip(tx_velocity_1h - 2, 0, 8) * (0.4 + 0.6 * is_high_risk_cat)
    logit += 1.8 * (time_since_last_tx_min < 3.0).astype(float) * (tx_velocity_1h >= 3).astype(float)

    logit += 3.8 * (low_trust * is_night)
    logit += 2.8 * (low_trust ** 1.2)

    logit += 1.35 * np.minimum(failed_pin_attempts_24h, 5)
    logit += 2.3 * ((failed_pin_attempts_24h >= 2).astype(float) * is_new_device)

    logit += 3.2 * (new_account * high_amt)
    logit += 1.8 * (new_account * is_crypto_or_elec)

    logit += 0.45 * np.clip(log_amt - 5.2, 0.0, 4.5)
    logit += 1.5 * (very_high_amt * (distance_from_home_km > 800.0).astype(float) * (1 - card_present))
    logit += 0.9 * (merchant_category == "crypto_exchange").astype(float)

    trusted_cardholder = (
        (account_age_days > 365)
        & (device_trust_score > 0.80)
        & (ip_country_mismatch == 0)
        & (is_new_device == 0)
        & (failed_pin_attempts_24h == 0)
    ).astype(float)
    logit -= 3.2 * trusted_cardholder
    logit -= 1.6 * card_present

    noisy_score = logit + rng.normal(loc=0.0, scale=0.60, size=n_samples)
    fraud_prob = _sigmoid(noisy_score * 2.5)
    is_fraud = (rng.random(n_samples) < fraud_prob).astype(int)
    baseline_compromise = rng.random(n_samples) < 0.0004
    is_fraud = np.where(baseline_compromise, 1, is_fraud)

    df = pd.DataFrame(
        {
            "amount": amount,
            "tx_velocity_1h": tx_velocity_1h,
            "tx_velocity_24h": tx_velocity_24h,
            "distance_from_home_km": distance_from_home_km,
            "time_since_last_tx_min": time_since_last_tx_min,
            "account_age_days": account_age_days,
            "device_trust_score": device_trust_score,
            "hour_of_day": hour_of_day,
            "merchant_category": merchant_category,
            "card_present": card_present,
            "ip_country_mismatch": ip_country_mismatch,
            "is_new_device": is_new_device,
            "failed_pin_attempts_24h": failed_pin_attempts_24h,
            "is_fraud": is_fraud,
        }
    )

    return df[RAW_FEATURE_COLUMNS + ["is_fraud"]]


# Generate the CSV dataset and print the resulting fraud rate.
def main() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    df = generate_transactions(n_samples=50_000, seed=42)
    df.to_csv(OUTPUT_PATH, index=False)
    fraud_count = int(df["is_fraud"].sum())
    fraud_rate = fraud_count / len(df)
    print(f"Generated {len(df):,} transactions -> {OUTPUT_PATH}")
    print(f"Fraud cases: {fraud_count:,} ({fraud_rate:.2%})")


if __name__ == "__main__":
    main()

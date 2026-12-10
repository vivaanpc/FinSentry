"""Stratified XGBoost training pipeline with imbalance handling and PR threshold tuning."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from backend.preprocess import RAW_FEATURE_COLUMNS, build_preprocessor, engineer_features

DATA_PATH = PROJECT_ROOT / "training" / "data" / "transactions.csv"
MODELS_DIR = PROJECT_ROOT / "backend" / "models"
ARTIFACTS_DIR = PROJECT_ROOT / "training" / "artifacts"

MODEL_VERSION = "1.0.0"
RANDOM_STATE = 42


def find_optimal_f1_threshold(y_true: np.ndarray, y_probs: np.ndarray) -> tuple[float, float]:
    """Find probability threshold on validation set that maximizes F1 score."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_probs)
    # precision_recall_curve returns len(thresholds) + 1 precision/recall elements
    prec = precisions[:-1]
    rec = recalls[:-1]
    denom = prec + rec
    f1_scores = np.where(denom > 0, 2.0 * prec * rec / denom, 0.0)

    valid_mask = (thresholds >= 0.05) & (thresholds <= 0.95)
    if np.any(valid_mask):
        masked_f1 = np.where(valid_mask, f1_scores, -1.0)
        best_idx = int(np.argmax(masked_f1))
    else:
        best_idx = int(np.argmax(f1_scores))

    return float(thresholds[best_idx]), float(f1_scores[best_idx])


def load_and_split_data(
    data_path: Path = DATA_PATH,
    seed: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Load transactions CSV and return deterministic stratified 70/15/15 splits."""
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Run `python training/generate_data.py` first."
        )

    df = pd.read_csv(data_path)
    X_raw = df[RAW_FEATURE_COLUMNS].copy()
    y = df["is_fraud"].astype(int).to_numpy()

    # 70% train, 30% temp
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_raw,
        y,
        test_size=0.30,
        stratify=y,
        random_state=seed,
    )

    # Split 30% temp equally into 15% val and 15% test
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=seed,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def train_model() -> dict:
    """Train XGBoost fraud detector, tune threshold on validation, and save artifacts."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train_raw, X_val_raw, X_test_raw, y_train, y_val, y_test = load_and_split_data()

    # Deterministic feature engineering
    X_train_eng = engineer_features(X_train_raw)
    X_val_eng = engineer_features(X_val_raw)
    X_test_eng = engineer_features(X_test_raw)

    # Fit preprocessor ONLY on train split (zero data leakage)
    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(X_train_eng)
    X_val = preprocessor.transform(X_val_eng)
    X_test = preprocessor.transform(X_test_eng)

    feature_names = list(preprocessor.get_feature_names_out())

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = float(neg_count / max(pos_count, 1))

    print(
        f"Train samples: {len(y_train):,} (fraud={pos_count:,}, legit={neg_count:,}, "
        f"scale_pos_weight={scale_pos_weight:.2f})"
    )
    print(f"Val samples:   {len(y_val):,} (fraud={int(y_val.sum()):,})")
    print(f"Test samples:  {len(y_test):,} (fraud={int(y_test.sum()):,})")

    model = XGBClassifier(
        n_estimators=700,
        max_depth=5,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=5,
        reg_alpha=0.5,
        reg_lambda=2.0,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        early_stopping_rounds=40,
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )

    model.fit(
        X_train,
        y_train,
        eval_set=[(X_train, y_train), (X_val, y_val)],
        verbose=False,
    )

    best_iteration = int(getattr(model, "best_iteration", model.n_estimators - 1))
    print(f"Best boosting iteration: {best_iteration}")

    # Validation threshold tuning
    val_probs = model.predict_proba(X_val)[:, 1]
    optimal_threshold, val_best_f1 = find_optimal_f1_threshold(y_val, val_probs)
    val_roc_auc = float(roc_auc_score(y_val, val_probs))
    val_pr_auc = float(average_precision_score(y_val, val_probs))
    print(
        f"Validation metrics -> ROC-AUC: {val_roc_auc:.4f}, PR-AUC: {val_pr_auc:.4f}, "
        f"Optimal Threshold: {optimal_threshold:.4f} (Val F1={val_best_f1:.4f})"
    )

    # Held-out test evaluation
    test_probs = model.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= optimal_threshold).astype(int)

    test_roc_auc = float(roc_auc_score(y_test, test_probs))
    test_pr_auc = float(average_precision_score(y_test, test_probs))
    test_f1 = float(f1_score(y_test, test_preds))
    test_precision = float(precision_score(y_test, test_preds, zero_division=0))
    test_recall = float(recall_score(y_test, test_preds, zero_division=0))
    cm = confusion_matrix(y_test, test_preds)
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    print("\n--- Held-Out Test Set Metrics ---")
    print(f"ROC-AUC:   {test_roc_auc:.4f}")
    print(f"PR-AUC:    {test_pr_auc:.4f}")
    print(f"F1 Score:  {test_f1:.4f}")
    print(f"Precision: {test_precision:.4f}")
    print(f"Recall:    {test_recall:.4f}")
    print(f"Confusion Matrix: TN={tn}, FP={fp}, FN={fn}, TP={tp}")

    # Save artifacts
    preprocessor_path = MODELS_DIR / "preprocessor.joblib"
    model_path = MODELS_DIR / "fraud_model.joblib"
    metadata_path = MODELS_DIR / "model_metadata.json"

    joblib.dump(preprocessor, preprocessor_path)
    joblib.dump(model, model_path)

    total_samples = len(y_train) + len(y_val) + len(y_test)
    total_fraud = int(y_train.sum() + y_val.sum() + y_test.sum())

    metadata = {
        "model_name": "FinSentry XGBoost Fraud Scorer",
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_features": RAW_FEATURE_COLUMNS,
        "transformed_features": feature_names,
        "optimal_threshold": round(optimal_threshold, 4),
        "best_iteration": best_iteration,
        "class_balance": {
            "total_samples": total_samples,
            "total_fraud": total_fraud,
            "fraud_rate": round(total_fraud / total_samples, 5),
            "train_samples": int(len(y_train)),
            "val_samples": int(len(y_val)),
            "test_samples": int(len(y_test)),
            "scale_pos_weight": round(scale_pos_weight, 4),
        },
        "validation_metrics": {
            "roc_auc": round(val_roc_auc, 4),
            "pr_auc": round(val_pr_auc, 4),
            "best_f1": round(val_best_f1, 4),
        },
        "test_metrics": {
            "roc_auc": round(test_roc_auc, 4),
            "pr_auc": round(test_pr_auc, 4),
            "f1": round(test_f1, 4),
            "precision": round(test_precision, 4),
            "recall": round(test_recall, 4),
            "confusion_matrix": {
                "tn": tn,
                "fp": fp,
                "fn": fn,
                "tp": tp,
                "matrix": [[tn, fp], [fn, tp]],
            },
        },
    }

    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\nSaved artifacts to {MODELS_DIR}")
    return metadata


if __name__ == "__main__":
    train_model()

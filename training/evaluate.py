"""Evaluate saved FinSentry artifacts on the held-out test split and save diagnostic plots."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import matplotlib
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from backend.preprocess import engineer_features
from training.train import ARTIFACTS_DIR, MODELS_DIR, load_and_split_data


def evaluate_model() -> dict:
    """Load saved artifacts, score held-out test set, print metrics, and generate plots."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    preprocessor = joblib.load(MODELS_DIR / "preprocessor.joblib")
    model = joblib.load(MODELS_DIR / "fraud_model.joblib")
    with open(MODELS_DIR / "model_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    threshold = float(metadata["optimal_threshold"])
    _, _, X_test_raw, _, _, y_test = load_and_split_data()

    X_test = preprocessor.transform(engineer_features(X_test_raw))
    test_probs = model.predict_proba(X_test)[:, 1]
    test_preds = (test_probs >= threshold).astype(int)

    roc_auc = float(roc_auc_score(y_test, test_probs))
    pr_auc = float(average_precision_score(y_test, test_probs))
    f1 = float(f1_score(y_test, test_preds))
    precision = float(precision_score(y_test, test_preds, zero_division=0))
    recall = float(recall_score(y_test, test_preds, zero_division=0))
    cm = confusion_matrix(y_test, test_preds)

    print("=== FinSentry Test Evaluation ===")
    print(f"Threshold: {threshold:.4f}")
    print(f"ROC-AUC:   {roc_auc:.4f}")
    print(f"PR-AUC:    {pr_auc:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print("Confusion Matrix:")
    print(cm)
    print("\nClassification Report:")
    print(classification_report(y_test, test_preds, target_names=["Legitimate", "Fraud"], digits=4))

    # Dark-mode styling for plots
    plt.rcParams.update(
        {
            "figure.facecolor": "#0b1120",
            "axes.facecolor": "#111827",
            "axes.edgecolor": "#334155",
            "axes.labelcolor": "#e2e8f0",
            "xtick.color": "#94a3b8",
            "ytick.color": "#94a3b8",
            "text.color": "#f8fafc",
            "grid.color": "#1e293b",
        }
    )

    # 1. Precision-Recall & ROC Curve figure saved to pr_curve.png
    precisions, recalls, pr_thresholds = precision_recall_curve(y_test, test_probs)
    fpr, tpr, _ = roc_curve(y_test, test_probs)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), dpi=150)

    axes[0].plot(recalls, precisions, color="#38bdf8", lw=2.2, label=f"PR Curve (AP = {pr_auc:.4f})")
    axes[0].scatter([recall], [precision], color="#f43f5e", s=70, zorder=5, label=f"Tuned Threshold ({threshold:.2f})")
    baseline = float(y_test.mean())
    axes[0].axhline(baseline, color="#64748b", linestyle="--", lw=1.2, label=f"No-Skill ({baseline:.3f})")
    axes[0].set_title("Precision-Recall Curve (Held-Out Test)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Recall")
    axes[0].set_ylabel("Precision")
    axes[0].set_xlim(0.0, 1.02)
    axes[0].set_ylim(0.0, 1.02)
    axes[0].grid(True, alpha=0.5)
    axes[0].legend(loc="lower left", facecolor="#0f172a", edgecolor="#334155")

    axes[1].plot(fpr, tpr, color="#10b981", lw=2.2, label=f"ROC Curve (AUC = {roc_auc:.4f})")
    axes[1].plot([0, 1], [0, 1], color="#64748b", linestyle="--", lw=1.2, label="Random")
    axes[1].set_title("ROC Curve (Held-Out Test)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("False Positive Rate")
    axes[1].set_ylabel("True Positive Rate")
    axes[1].set_xlim(0.0, 1.0)
    axes[1].set_ylim(0.0, 1.02)
    axes[1].grid(True, alpha=0.5)
    axes[1].legend(loc="lower right", facecolor="#0f172a", edgecolor="#334155")

    fig.tight_layout()
    pr_plot_path = ARTIFACTS_DIR / "pr_curve.png"
    fig.savefig(pr_plot_path, bbox_inches="tight")
    plt.close(fig)

    # 2. Top Feature Importances figure saved to feature_importance.png
    feature_names = np.array(preprocessor.get_feature_names_out())
    importances = model.feature_importances_
    top_k = min(15, len(feature_names))
    top_idx = np.argsort(importances)[-top_k:]

    fig, ax = plt.subplots(figsize=(9, 6), dpi=150)
    ax.barh(feature_names[top_idx], importances[top_idx], color="#38bdf8", edgecolor="#0284c7")
    ax.set_title("Top XGBoost Feature Importances (Gain)", fontsize=12, fontweight="bold")
    ax.set_xlabel("Relative Gain Importance")
    ax.grid(True, axis="x", alpha=0.45)
    fig.tight_layout()
    fi_plot_path = ARTIFACTS_DIR / "feature_importance.png"
    fig.savefig(fi_plot_path, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved evaluation plots to: {pr_plot_path} and {fi_plot_path}")
    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "pr_curve_path": str(pr_plot_path),
        "feature_importance_path": str(fi_plot_path),
    }


if __name__ == "__main__":
    evaluate_model()

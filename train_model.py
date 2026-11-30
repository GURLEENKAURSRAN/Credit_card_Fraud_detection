
"""
Train and evaluate credit-card fraud detection models.

Important:
- The original dataset is split BEFORE any resampling or scaling.
- Logistic Regression uses scaling + RandomOverSampler inside an imbalanced-learn Pipeline.
- Random Forest uses class_weight and does not require feature scaling.
- The held-out test set is never resampled.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, average_precision_score, classification_report,
    confusion_matrix, f1_score, precision_recall_curve, precision_score, recall_score,
    roc_auc_score, roc_curve
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data" / "creditcard.csv"
ARTIFACT_DIR = ROOT / "artifacts"
TARGET = "Class"


def evaluate_model(model, X_test, y_test, threshold=0.5):
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1_score": float(f1_score(y_test, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "pr_auc": float(average_precision_score(y_test, probabilities)),
        "confusion_matrix": matrix.tolist(),
        "classification_report": classification_report(
            y_test, predictions, target_names=["Legitimate", "Fraud"],
            output_dict=True, zero_division=0
        ),
        "false_positives": int(matrix[0, 1]),
        "false_negatives": int(matrix[1, 0]),
        "true_negatives": int(matrix[0, 0]),
        "true_positives": int(matrix[1, 1]),
    }


def main():
    parser = argparse.ArgumentParser(description="Train credit-card fraud detection models.")
    parser.add_argument("--data", default=str(DEFAULT_DATA), help="Path to creditcard.csv")
    parser.add_argument("--trees", type=int, default=250, help="Number of Random Forest trees")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}\n"
            "Place creditcard.csv inside the project's data/ folder."
        )

    print(f"Loading dataset: {data_path}")
    data = pd.read_csv(data_path)

    if TARGET not in data.columns:
        raise ValueError("Dataset must contain a 'Class' target column.")
    if data[TARGET].isna().any():
        raise ValueError("Target column contains missing values.")
    if not set(data[TARGET].unique()).issubset({0, 1}):
        raise ValueError("Expected binary target values: 0 (legitimate), 1 (fraud).")

    feature_names = [column for column in data.columns if column != TARGET]
    X = data[feature_names].replace([np.inf, -np.inf], np.nan)
    y = data[TARGET].astype(int)

    if X.isna().any().any():
        raise ValueError("Feature columns contain missing or infinite values. Clean the dataset first.")

    print("\nDataset shape:", data.shape)
    print("Class distribution:\n", y.value_counts().sort_index())
    print("Fraud percentage: {:.4f}%".format(100 * y.mean()))

    # Split first. The test set remains untouched throughout training.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print("\nTraining Logistic Regression pipeline...")
    logistic_model = ImbPipeline(steps=[
        ("scaler", StandardScaler()),
        ("sampler", RandomOverSampler(random_state=42)),
        ("classifier", LogisticRegression(
            solver="liblinear", C=1.0, max_iter=1000, random_state=42
        ))
    ])
    logistic_model.fit(X_train, y_train)

    print("Training Random Forest...")
    forest_model = RandomForestClassifier(
        n_estimators=args.trees,
        max_depth=16,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )
    forest_model.fit(X_train, y_train)

    print("\nEvaluating both models on the same untouched test set...")
    results = {
        "Logistic Regression": evaluate_model(logistic_model, X_test, y_test),
        "Random Forest": evaluate_model(forest_model, X_test, y_test),
    }

    for name, metrics in results.items():
        print(f"\n{name}")
        print("Accuracy : {:.4f}".format(metrics["accuracy"]))
        print("Precision: {:.4f}".format(metrics["precision"]))
        print("Recall   : {:.4f}".format(metrics["recall"]))
        print("F1-score : {:.4f}".format(metrics["f1_score"]))
        print("ROC-AUC  : {:.4f}".format(metrics["roc_auc"]))
        print("PR-AUC   : {:.4f}".format(metrics["pr_auc"]))
        print("Confusion matrix:\n", np.array(metrics["confusion_matrix"]))

    # Random Forest is the deployed model. Both models remain available for comparison.
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": forest_model,
        "model_name": "Random Forest",
        "feature_names": feature_names,
        "threshold": 0.5,
        "dataset_rows": int(len(data)),
        "fraud_count": int(y.sum()),
        "legitimate_count": int((y == 0).sum()),
        "test_size": 0.20,
        "random_state": 42,
    }
    joblib.dump(bundle, ARTIFACT_DIR / "fraud_detection_model.joblib", compress=3)
    joblib.dump(logistic_model, ARTIFACT_DIR / "logistic_regression_baseline.joblib", compress=3)

    summary = {
        "dataset_rows": int(len(data)),
        "feature_count": int(len(feature_names)),
        "fraud_count": int(y.sum()),
        "legitimate_count": int((y == 0).sum()),
        "fraud_percentage": float(100 * y.mean()),
        "test_rows": int(len(X_test)),
        "models": results,
        "deployed_model": "Random Forest",
        "decision_threshold": 0.5,
        "notes": [
            "The dataset was split before model fitting.",
            "Only the training partition was used to fit each model.",
            "The test partition was not oversampled.",
            "Random Forest is the model used by the Streamlit application."
        ]
    }
    with open(ARTIFACT_DIR / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    # Export sampled test curves and feature importances for fast visual telemetry
    def subsample_curve(x, y, n=60):
        idx = np.round(np.linspace(0, len(x) - 1, min(len(x), n))).astype(int)
        return [round(float(x[i]), 5) for i in idx], [round(float(y[i]), 5) for i in idx]

    rf_probs = forest_model.predict_proba(X_test)[:, 1]
    rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_probs)
    rf_prec, rf_rec, _ = precision_recall_curve(y_test, rf_probs)

    lr_probs = logistic_model.predict_proba(X_test)[:, 1]
    lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_probs)
    lr_prec, lr_rec, _ = precision_recall_curve(y_test, lr_probs)

    curves = {
        "Random Forest": {
            "roc": {"fpr": subsample_curve(rf_fpr, rf_tpr)[0], "tpr": subsample_curve(rf_fpr, rf_tpr)[1]},
            "pr": {"recall": subsample_curve(rf_rec, rf_prec)[0], "precision": subsample_curve(rf_rec, rf_prec)[1]}
        },
        "Logistic Regression": {
            "roc": {"fpr": subsample_curve(lr_fpr, lr_tpr)[0], "tpr": subsample_curve(lr_fpr, lr_tpr)[1]},
            "pr": {"recall": subsample_curve(lr_rec, lr_prec)[0], "precision": subsample_curve(lr_rec, lr_prec)[1]}
        }
    }
    feat_imp = sorted([
        {"feature": f, "importance": round(float(imp), 5)}
        for f, imp in zip(feature_names, forest_model.feature_importances_)
    ], key=lambda x: x["importance"], reverse=True)

    with open(ARTIFACT_DIR / "curve_data.json", "w", encoding="utf-8") as file:
        json.dump({"curves": curves, "feature_importances": feat_imp}, file, indent=2)

    print("\nTraining completed.")
    print(f"Saved model: {ARTIFACT_DIR / 'fraud_detection_model.joblib'}")
    print(f"Saved metrics: {ARTIFACT_DIR / 'metrics.json'}")


if __name__ == "__main__":
    main()

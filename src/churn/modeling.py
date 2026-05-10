import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from xgboost import XGBClassifier


class ModelTrainer:
    def __init__(self, config):
        self.config = config

    def train_logistic_regression(self, X, y):
        model = LogisticRegression(**self.config.MODEL_CONFIGS["logistic_regression"])
        model.fit(X, y)
        return model

    def train_xgboost(self, X, y):
        model = XGBClassifier(**self.config.MODEL_CONFIGS["xgboost"])
        model.fit(X, y)
        return model

    def train_models(self, X, y):
        """Train both logistic regression and XGBoost models."""
        models = {
            "logistic_regression": self.train_logistic_regression(X, y),
            "xgboost": self.train_xgboost(X, y),
        }
        return models

    def evaluate_model(self, model, X, y_true, threshold=0.5):
        y_prob = model.predict_proba(X)[:, 1]
        y_pred = (y_prob >= threshold).astype(int)

        metrics = {
            "accuracy": accuracy_score(y_true, y_pred),
            "roc_auc": roc_auc_score(y_true, y_prob),
            "f1": f1_score(y_true, y_pred),
            "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
            "classification_report": classification_report(y_true, y_pred, output_dict=True),
        }
        return metrics


def tune_threshold(model, X, y_true):
    y_prob = model.predict_proba(X)[:, 1]
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    f1_scores = 2 * precision * recall / np.maximum(precision + recall, 1e-8)
    best_idx = np.nanargmax(f1_scores)
    best_threshold = thresholds[best_idx] if best_idx < len(thresholds) else 0.5

    return {
        "best_threshold": float(best_threshold),
        "best_f1": float(f1_scores[best_idx]),
        "precision": float(precision[best_idx]),
        "recall": float(recall[best_idx]),
    }


def save_model(obj, path):
    joblib.dump(obj, path)


def load_model(path):
    return joblib.load(path)


def save_models(models, base_path):
    for name, model in models.items():
        save_model(model, base_path / f"{name}.joblib")


def save_pipeline(pipeline, path):
    save_model(pipeline, path)


def load_pipeline(path):
    return load_model(path)

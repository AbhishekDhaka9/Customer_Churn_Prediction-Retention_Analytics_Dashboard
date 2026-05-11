import pandas as pd
import shap


class ExplainabilityAnalyzer:
    def __init__(self, config):
        self.config = config

    def compute_shap_values(self, model, X, sample_size=200):
        """Compute SHAP values for a fitted model and training data."""
        sample = X.sample(n=min(sample_size, len(X)), random_state=self.config.RANDOM_STATE)

        if hasattr(model, "predict_proba") and model.__class__.__name__.lower().startswith("xgb"):
            explainer = shap.TreeExplainer(model)
        else:
            explainer = shap.LinearExplainer(model, sample)

        shap_values = explainer.shap_values(sample)
        return sample, shap_values, explainer

    def feature_importance_summary(self, model, feature_names):
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
        elif hasattr(model, "coef_"):
            importances = abs(model.coef_[0])
        else:
            raise ValueError("Model does not expose coefficients or feature_importances_.")

        importance_df = pd.DataFrame(
            {"feature": feature_names, "importance": importances}
        ).sort_values(by="importance", ascending=False)
        return importance_df

    def analyze(self, models, X_train, X_test, y_train, y_test):
        """Analyze models with evaluation, feature importance, and SHAP."""
        results = {}
        for name, model in models.items():
            # Evaluate
            metrics = self.evaluate_model(model, X_test, y_test)
            # Feature importance
            # Note: feature_names after preprocessing might be different, but for simplicity
            importance = self.feature_importance_summary(model, [f"feature_{i}" for i in range(X_train.shape[1])])
            # SHAP
            sample, shap_vals, explainer = self.compute_shap_values(model, pd.DataFrame(X_train))

            results[name] = {
                "metrics": metrics,
                "importance": importance,
                "shap_sample": sample,
                "shap_values": shap_vals,
                "explainer": explainer,
            }
        return results

    def evaluate_model(self, model, X, y_true, threshold=0.5):
        from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, confusion_matrix, classification_report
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

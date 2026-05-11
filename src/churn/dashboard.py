import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os


class Dashboard:
    def __init__(self, config):
        self.config = config
        self.output_dir = config.OUTPUT_DIR
        os.makedirs(self.output_dir, exist_ok=True)

    def generate(self, results, data):
        """Generate analytics dashboard with visualizations."""
        # Churn rate by segments
        self.plot_churn_by_segments(data)

        # Model performance comparison
        self.plot_model_comparison(results)

        # Feature importance
        for name, res in results.items():
            self.plot_feature_importance(res['importance'], name)

        # SHAP summary plot
        for name, res in results.items():
            self.plot_shap_summary(res['shap_values'], res['shap_sample'], name)

        print(f"Dashboard plots saved to {self.output_dir}")

    def plot_churn_by_segments(self, data):
        """Plot churn rate by various segments."""
        segments = ['Contract', 'InternetService', 'SeniorCitizen']
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        for i, seg in enumerate(segments):
            churn_rate = data.groupby(seg)[self.config.CHURN_TARGET].mean()
            churn_rate.plot(kind='bar', ax=axes[i], title=f'Churn Rate by {seg}')
            axes[i].set_ylabel('Churn Rate')
        plt.tight_layout()
        plt.savefig(os.path.join(self.output_dir, 'churn_by_segments.png'))
        plt.close()

    def plot_model_comparison(self, results):
        """Compare model performances."""
        metrics = ['accuracy', 'roc_auc', 'f1']
        comp = {name: [res['metrics'][m] for m in metrics] for name, res in results.items()}
        df = pd.DataFrame(comp, index=metrics).T
        df.plot(kind='bar', figsize=(10, 6))
        plt.title('Model Performance Comparison')
        plt.ylabel('Score')
        plt.savefig(os.path.join(self.output_dir, 'model_comparison.png'))
        plt.close()

    def plot_feature_importance(self, importance_df, model_name):
        """Plot feature importance."""
        plt.figure(figsize=(10, 6))
        sns.barplot(x='importance', y='feature', data=importance_df.head(10))
        plt.title(f'Feature Importance - {model_name}')
        plt.savefig(os.path.join(self.output_dir, f'feature_importance_{model_name}.png'))
        plt.close()

    def plot_shap_summary(self, shap_values, sample, model_name):
        """Plot SHAP summary."""
        import shap
        plt.figure()
        shap.summary_plot(shap_values, sample, show=False)
        plt.title(f'SHAP Summary - {model_name}')
        plt.savefig(os.path.join(self.output_dir, f'shap_summary_{model_name}.png'))
        plt.close()
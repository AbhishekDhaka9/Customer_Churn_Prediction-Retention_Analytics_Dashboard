"""
Customer Churn Prediction & Retention Analytics Dashboard
Main entry point to run the entire pipeline in a single step.
"""

import sys
import os

# Add src to path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from churn.config import Config
from churn.data_loader import DataLoader
from churn.preprocessing import Preprocessor
from churn.modeling import ModelTrainer
from churn.explainability import ExplainabilityAnalyzer
from churn.dashboard import Dashboard

def main():
    """Run the complete customer churn prediction pipeline."""
    print("Starting Customer Churn Prediction & Retention Analytics Dashboard...")

    # Load configuration
    config = Config()
    print("Configuration loaded.")

    # Load data
    data_loader = DataLoader(config)
    data = data_loader.load_data()
    print("Data loaded successfully.")

    # Preprocess data
    preprocessor = Preprocessor(config)
    X_train, X_test, y_train, y_test = preprocessor.preprocess(data)
    print("Data preprocessing completed.")

    # Train models
    model_trainer = ModelTrainer(config)
    models = model_trainer.train_models(X_train, y_train)
    print("Model training completed.")

    # Evaluate and explain models
    explainer = ExplainabilityAnalyzer(config)
    results = explainer.analyze(models, X_train, X_test, y_train, y_test)
    print("Model evaluation and explainability analysis completed.")

    # Generate dashboard
    dashboard = Dashboard(config)
    dashboard.generate(results, data)
    print("Dashboard generated. Check the output directory for visualizations.")

    print("Pipeline execution completed successfully!")

if __name__ == "__main__":
    main()
    
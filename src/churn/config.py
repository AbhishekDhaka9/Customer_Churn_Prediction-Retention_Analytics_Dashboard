from pathlib import Path


class Config:
    def __init__(self):
        self.BASE_DIR = Path(__file__).resolve().parents[1]
        self.DATA_PATH = self.BASE_DIR / "data" / "telecom_churn.csv"
        self.MODEL_DIR = self.BASE_DIR / "models"
        self.OUTPUT_DIR = self.BASE_DIR / "output"
        self.CHURN_TARGET = "Churn"
        self.RANDOM_STATE = 42

        self.NUMERIC_FEATURES = [
            "tenure",
            "MonthlyCharges",
            "TotalCharges",
        ]
        self.CATEGORICAL_FEATURES = [
            "gender",
            "SeniorCitizen",
            "Partner",
            "Dependents",
            "PhoneService",
            "MultipleLines",
            "InternetService",
            "OnlineSecurity",
            "OnlineBackup",
            "DeviceProtection",
            "TechSupport",
            "StreamingTV",
            "StreamingMovies",
            "Contract",
            "PaperlessBilling",
            "PaymentMethod",
        ]

        self.MODEL_CONFIGS = {
            "logistic_regression": {
                "solver": "liblinear",
                "class_weight": "balanced",
                "random_state": self.RANDOM_STATE,
            },
            "xgboost": {
                "n_estimators": 200,
                "learning_rate": 0.05,
                "use_label_encoder": False,
                "eval_metric": "logloss",
                "random_state": self.RANDOM_STATE,
                "n_jobs": -1,
            },
        }

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


class Preprocessor:
    def __init__(self, config):
        self.config = config
        self.pipeline = self.build_preprocessing_pipeline()

    def build_preprocessing_pipeline(self):
        """Create a preprocessing pipeline for numeric and categorical columns."""
        numeric_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]
        )

        categorical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="constant", fill_value="missing")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )

        preprocessor = ColumnTransformer(
            transformers=[
                ("numeric", numeric_transformer, self.config.NUMERIC_FEATURES),
                ("categorical", categorical_transformer, self.config.CATEGORICAL_FEATURES),
            ],
            remainder="drop",
        )

        return preprocessor

    def preprocess(self, data):
        """Apply preprocessing to the data and return train/test splits."""
        # Assuming data_loader.split_data is called separately, but here we need to preprocess after split.
        # For simplicity, preprocess the entire data, but actually, fit on train, transform on all.
        # But since main.py calls preprocess after load, and before train, we need to split first.
        # Wait, in main.py, I have data = data_loader.load_data(), then X_train, etc = preprocessor.preprocess(data)
        # So, preprocess should take data and return processed X_train, X_test, y_train, y_test

        # First split
        from churn.data_loader import DataLoader
        dl = DataLoader(self.config)
        X_train, X_val, X_test, y_train, y_val, y_test = dl.split_data(data)

        # Fit on train
        self.pipeline.fit(X_train)

        # Transform
        X_train_processed = self.pipeline.transform(X_train)
        X_test_processed = self.pipeline.transform(X_test)

        return X_train_processed, X_test_processed, y_train, y_test

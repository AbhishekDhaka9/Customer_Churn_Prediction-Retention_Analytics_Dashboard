import pandas as pd
import requests
from sklearn.model_selection import train_test_split
import os


class DataLoader:
    def __init__(self, config):
        self.config = config

    def load_data(self):
        """Read raw dataset from disk, download if not present."""
        if not os.path.exists(self.config.DATA_PATH):
            print("Data file not found. Downloading sample telecom churn dataset...")
            self.download_data()
        df = pd.read_csv(self.config.DATA_PATH)
        # Clean TotalCharges
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
        # Encode target
        df[self.config.CHURN_TARGET] = df[self.config.CHURN_TARGET].map({'No': 0, 'Yes': 1})
        return df

    def download_data(self):
        """Download telecom churn dataset."""
        # Using a public dataset URL (placeholder, replace with actual)
        url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
        response = requests.get(url)
        os.makedirs(self.config.DATA_PATH.parent, exist_ok=True)
        with open(self.config.DATA_PATH, 'wb') as f:
            f.write(response.content)
        print("Data downloaded.")

    def split_data(self, df, test_size=0.2, val_size=0.1):
        """Split data into train, validation, and test sets with stratification."""
        X = df.drop(columns=[self.config.CHURN_TARGET, 'customerID'])
        y = df[self.config.CHURN_TARGET]

        X_train_full, X_test, y_train_full, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            stratify=y,
            random_state=self.config.RANDOM_STATE,
        )

        val_ratio = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_train_full,
            y_train_full,
            test_size=val_ratio,
            stratify=y_train_full,
            random_state=self.config.RANDOM_STATE,
        )

        return X_train, X_val, X_test, y_train, y_val, y_test

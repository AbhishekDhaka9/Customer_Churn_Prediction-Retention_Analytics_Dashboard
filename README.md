# Customer Churn Prediction & Retention Analytics Dashboard

This project implements an end-to-end customer churn prediction pipeline for a telecom dataset, including feature engineering, model training, explainability, threshold optimization, and analytics dashboard generation.

## Structure

- `src/churn/` - reusable modules for data loading, preprocessing, modeling, explainability, and dashboard plots
- `scripts/` - entrypoint scripts for training and dashboard generation
- `data/` - dataset storage and raw data placeholder
- `models/` - trained model artifacts and serialized objects

## Setup

```bash
python -m pip install -r requirements.txt
```

## Usage

Train models:

```bash
python scripts/train.py
```

Generate analytics dashboard figures:

```bash
python scripts/run_dashboard.py
```

"""Train a classifier on the prepared data, save the model, and export metrics."""

import json
from pathlib import Path

import joblib
import pandas as pd
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def build_model(train_params: dict):
    """Instantiate the configured classifier from params.yaml."""
    model_type = train_params.get("model_type", "RandomForestClassifier")
    if model_type == "RandomForestClassifier":
        return RandomForestClassifier(
            n_estimators=train_params["n_estimators"],
            max_depth=train_params["max_depth"],
            random_state=train_params["random_state"],
        )
    if model_type == "LogisticRegression":
        return LogisticRegression(
            C=train_params.get("C", 1.0),
            max_iter=train_params.get("max_iter", 1000),
            random_state=train_params["random_state"],
        )
    raise ValueError(f"Unsupported model_type: {model_type}")


def main() -> None:
    """Train classifier, save serialized model, and write evaluation metrics."""
    with open("params.yaml", "r", encoding="utf-8") as f:
        train_params = yaml.safe_load(f)["train"]

    train_df = pd.read_csv("data/processed/train.csv")
    test_df = pd.read_csv("data/processed/test.csv")

    X_train = train_df.drop(columns=["target"])
    y_train = train_df["target"]
    X_test = test_df.drop(columns=["target"])
    y_test = test_df["target"]

    model = build_model(train_params)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred)), 4),
        "recall": round(float(recall_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
    }

    model_path = Path("models/model.pkl")
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    with open("metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Saved model to {model_path} and metrics to metrics.json: {metrics}")


if __name__ == "__main__":
    main()

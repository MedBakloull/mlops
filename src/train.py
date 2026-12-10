"""Train a classifier on the prepared data, save the model, and log to MLflow."""

import hashlib
import json
import subprocess
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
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


def get_git_commit() -> str:
    """Return the short Git commit hash for traceability."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def get_data_md5(data_path: Path) -> str:
    """Read data MD5 from dvc.lock if present, otherwise hash the file directly."""
    lock_path = Path("dvc.lock")
    if lock_path.exists():
        with open(lock_path, "r", encoding="utf-8") as f:
            lock_data = yaml.safe_load(f) or {}
        prepare_outs = lock_data.get("stages", {}).get("prepare", {}).get("outs", [])
        target_str = str(data_path).replace("\\", "/")
        for out in prepare_outs:
            if out.get("path", "").replace("\\", "/") == target_str and "md5" in out:
                return out["md5"]
    return hashlib.md5(data_path.read_bytes()).hexdigest()


def main() -> None:
    """Train classifier, save artifacts, and log parameters/metrics/tags to MLflow."""
    with open("params.yaml", "r", encoding="utf-8") as f:
        all_params = yaml.safe_load(f)
    prepare_params = all_params.get("prepare", {})
    train_params = all_params["train"]

    train_path = Path("data/processed/train.csv")
    train_df = pd.read_csv(train_path)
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

    git_commit = get_git_commit()
    data_md5 = get_data_md5(train_path)

    mlflow.set_experiment("breast-cancer-mlops")
    with mlflow.start_run():
        mlflow.set_tag("git_commit", git_commit)
        mlflow.set_tag("data_md5", data_md5)
        mlflow.log_params(
            {
                **{f"prepare.{k}": v for k, v in prepare_params.items()},
                **{f"train.{k}": v for k, v in train_params.items()},
            }
        )
        mlflow.log_metrics(metrics)
        mlflow.log_artifact(str(model_path), artifact_path="model")
        mlflow.log_artifact("metrics.json")
        mlflow.sklearn.log_model(
            model,
            name="sklearn_model",
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )

    print(
        f"Saved model to {model_path}, metrics to metrics.json: {metrics} "
        f"(git_commit={git_commit}, data_md5={data_md5})"
    )


if __name__ == "__main__":
    main()

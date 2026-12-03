"""Split the raw dataset into train/test sets and normalize features."""

from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def main() -> None:
    """Load raw data, apply train/test split and StandardScaler, and save CSVs."""
    with open("params.yaml", "r", encoding="utf-8") as f:
        params = yaml.safe_load(f)["prepare"]

    raw_path = Path("data/raw/breast_cancer.csv")
    df = pd.read_csv(raw_path)

    X = df.drop(columns=["target"])
    y = df["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=params["test_size"],
        random_state=params["random_state"],
        stratify=y,
    )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X_train.columns, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=X_test.columns, index=X_test.index
    )

    train_df = X_train_scaled.copy()
    train_df["target"] = y_train
    test_df = X_test_scaled.copy()
    test_df["target"] = y_test

    processed_dir = Path("data/processed")
    processed_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(processed_dir / "train.csv", index=False)
    test_df.to_csv(processed_dir / "test.csv", index=False)
    print(
        f"Prepared train ({len(train_df)} rows) and test ({len(test_df)} rows) in {processed_dir}"
    )


if __name__ == "__main__":
    main()

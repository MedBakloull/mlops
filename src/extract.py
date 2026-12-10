"""Extract the Breast Cancer dataset and save it to data/raw/breast_cancer.csv."""

from pathlib import Path

from sklearn.datasets import load_breast_cancer


def main() -> None:
    """Load scikit-learn's Breast Cancer dataset and export as CSV."""
    output_path = Path("data/raw/breast_cancer.csv")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dataset = load_breast_cancer(as_frame=True)
    df = dataset.frame.sample(frac=0.4, random_state=42)
    df.to_csv(output_path, index=False)
    print(f"Extracted {len(df)} rows and {len(df.columns)} columns to {output_path}")


if __name__ == "__main__":
    main()

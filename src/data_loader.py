from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET_PATH = PROJECT_ROOT / "data" / "Phishing_Email.csv"


def load_data(filepath=DEFAULT_DATASET_PATH):
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"Dataset not found at {filepath}")
    return pd.read_csv(filepath)


if __name__ == "__main__":
    df = load_data()
    print(df.head())

"""Load the trained model and predict the Iris species for one flower."""

import argparse
from pathlib import Path

import joblib
import pandas as pd

from src.data_loader import FEATURE_COLUMNS, TARGET_NAMES


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "artifacts" / "best_iris_model.joblib"


def predict_species(
    sepal_length: float,
    sepal_width: float,
    petal_length: float,
    petal_width: float,
) -> str:
    """Return the predicted species name for four flower measurements."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run `python -m src.train` first."
        )

    model = joblib.load(MODEL_PATH)
    sample = pd.DataFrame(
        [[sepal_length, sepal_width, petal_length, petal_width]],
        columns=FEATURE_COLUMNS,
    )
    prediction = int(model.predict(sample)[0])
    return TARGET_NAMES[prediction]


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict an Iris flower species.")
    parser.add_argument("--sepal-length", type=float, required=True)
    parser.add_argument("--sepal-width", type=float, required=True)
    parser.add_argument("--petal-length", type=float, required=True)
    parser.add_argument("--petal-width", type=float, required=True)
    args = parser.parse_args()

    result = predict_species(
        args.sepal_length,
        args.sepal_width,
        args.petal_length,
        args.petal_width,
    )
    print(f"Predicted species: {result}")


if __name__ == "__main__":
    main()

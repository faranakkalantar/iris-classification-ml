"""Dataset loading utilities for the Iris classification project."""

from sklearn.datasets import load_iris
import pandas as pd


FEATURE_COLUMNS = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]
TARGET_NAMES = ["setosa", "versicolor", "virginica"]


def load_iris_data() -> tuple[pd.DataFrame, pd.Series]:
    """Return Iris features and target labels as pandas objects."""
    dataset = load_iris(as_frame=True)
    X = dataset.data.copy()
    y = dataset.target.copy()
    return X, y


def load_iris_frame() -> pd.DataFrame:
    """Return a single DataFrame containing features and target."""
    X, y = load_iris_data()
    frame = X.copy()
    frame["target"] = y
    frame["species"] = y.map(dict(enumerate(TARGET_NAMES)))
    return frame

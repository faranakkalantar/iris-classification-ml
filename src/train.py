"""Train, compare, evaluate, and save Iris classification models."""

from pathlib import Path
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_loader import load_iris_data, TARGET_NAMES


ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts"
FIGURE_DIR = ROOT / "reports" / "figures"
RANDOM_STATE = 42


def build_models() -> dict:
    """Create candidate classifiers; scaling is fitted only on training data."""
    return {
        "KNN": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", KNeighborsClassifier(n_neighbors=5)),
        ]),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=4, random_state=RANDOM_STATE
        ),
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
        ]),
        "SVM": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)),
        ]),
    }


def train_and_evaluate() -> tuple[object, pd.DataFrame, dict]:
    """Train candidates, compare test scores, save the best model and reports."""
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)

    X, y = load_iris_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    results = []
    fitted_models = {}

    for name, model in build_models().items():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)
        accuracy = accuracy_score(y_test, predictions)
        results.append({"model": name, "accuracy": accuracy})
        fitted_models[name] = model
        print(f"{name:20s} accuracy: {accuracy:.4f}")

    comparison = pd.DataFrame(results).sort_values(
        "accuracy", ascending=False
    ).reset_index(drop=True)
    comparison.to_csv(ARTIFACT_DIR / "model_comparison.csv", index=False)

    best_name = comparison.loc[0, "model"]
    best_model = fitted_models[best_name]
    best_predictions = best_model.predict(X_test)

    report = classification_report(
        y_test,
        best_predictions,
        target_names=TARGET_NAMES,
        output_dict=True,
        zero_division=0,
    )
    metrics = {
        "best_model": best_name,
        "accuracy": float(accuracy_score(y_test, best_predictions)),
        "random_state": RANDOM_STATE,
        "test_size": 0.2,
        "classification_report": report,
    }

    joblib.dump(best_model, ARTIFACT_DIR / "best_iris_model.joblib")
    with (ARTIFACT_DIR / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=4)

    matrix = confusion_matrix(y_test, best_predictions)
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=TARGET_NAMES,
        yticklabels=TARGET_NAMES,
    )
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title(f"Confusion Matrix — {best_name}")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    print("\nModel comparison:")
    print(comparison.to_string(index=False))
    print(f"\nBest model: {best_name}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print("\nClassification report:")
    print(classification_report(
        y_test, best_predictions, target_names=TARGET_NAMES, zero_division=0
    ))
    print(f"\nSaved model and metrics in: {ARTIFACT_DIR}")

    return best_model, comparison, metrics


if __name__ == "__main__":
    train_and_evaluate()

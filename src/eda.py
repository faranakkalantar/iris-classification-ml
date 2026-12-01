"""Exploratory data analysis and chart generation."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Allows chart generation in terminals without a GUI.
import matplotlib.pyplot as plt
import seaborn as sns

from src.data_loader import load_iris_frame, FEATURE_COLUMNS


ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIR = ROOT / "reports" / "figures"


def run_eda() -> None:
    """Print dataset summaries and save a set of EDA figures."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    data = load_iris_frame()

    print("\nDataset shape:", data.shape)
    print("\nFirst five rows:\n", data.head().to_string(index=False))
    print("\nMissing values:\n", data.isna().sum())
    print("\nClass counts:\n", data["species"].value_counts())
    print("\nFeature summary:\n", data[FEATURE_COLUMNS].describe().round(2))

    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(7, 4))
    sns.countplot(data=data, x="species", order=["setosa", "versicolor", "virginica"])
    plt.title("Iris Class Distribution")
    plt.xlabel("Species")
    plt.ylabel("Number of samples")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "class_distribution.png", dpi=150)
    plt.close()

    melted = data.melt(
        id_vars="species",
        value_vars=FEATURE_COLUMNS,
        var_name="feature",
        value_name="measurement",
    )
    plt.figure(figsize=(10, 5))
    sns.boxplot(data=melted, x="feature", y="measurement", hue="species")
    plt.xticks(rotation=20, ha="right")
    plt.title("Feature Distributions by Species")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "feature_distributions.png", dpi=150)
    plt.close()

    plt.figure(figsize=(7, 5))
    sns.heatmap(data[FEATURE_COLUMNS].corr(), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Feature Correlation")
    plt.tight_layout()
    plt.savefig(FIGURE_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()

    pair = sns.pairplot(data, vars=FEATURE_COLUMNS, hue="species", corner=True)
    pair.fig.suptitle("Iris Feature Relationships", y=1.02)
    pair.savefig(FIGURE_DIR / "pairplot.png", dpi=150)
    plt.close("all")

    print(f"\nCharts saved to: {FIGURE_DIR}")


if __name__ == "__main__":
    run_eda()

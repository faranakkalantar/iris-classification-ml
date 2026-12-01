# Iris Flower Classification

A reproducible, end-to-end machine learning project that classifies Iris flowers into
Setosa, Versicolor, or Virginica using scikit-learn.

## Features
- Loads the built-in Iris dataset (no manual dataset download required)
- Exploratory data analysis (summary, class distribution, correlation, pair plot)
- Stratified train/test split
- Compares K-Nearest Neighbors, Decision Tree, Logistic Regression, and SVM
- Uses scaling pipelines where appropriate to prevent data leakage
- Reports accuracy, classification report, and confusion matrix
- Saves the best model and evaluation artifacts
- Includes tests, command-line prediction, and an interactive Streamlit web app

## Project structure

```text
iris-classification-ml/
├── app.py                     # Interactive Streamlit web interface
├── artifacts/                 # Generated model and metrics (created at runtime)
├── reports/figures/           # Generated charts (created at runtime)
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── eda.py
│   ├── evaluate.py
│   ├── predict.py
│   └── train.py
├── tests/
│   ├── conftest.py
│   ├── test_data.py
│   └── test_model.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Requirements
- Python 3.10 or newer
- pip

## Setup

### Windows PowerShell

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this in the current terminal only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the project

Run exploratory data analysis and generate charts:

```bash
python -m src.eda
```

Train and compare all models, evaluate them on a held-out test set, and save the best model:

```bash
python -m src.train
```

Make a prediction using the saved best model (measurements are in cm):

```bash
python -m src.predict --sepal-length 5.1 --sepal-width 3.5 --petal-length 1.4 --petal-width 0.2
```

Launch the interactive web app (after training the model):

```bash
streamlit run app.py
```

Your browser will open the Iris Classifier dashboard. Enter the four measurements in the sidebar and click **تشخیص گونه گل**.

Run tests:

```bash
python -m pytest -v
```

## Outputs

After running the commands, generated files are placed in:
- `reports/figures/`: class distribution, feature distributions, correlation heatmap, pair plot, confusion matrix
- `artifacts/`: `best_iris_model.joblib`, `model_comparison.csv`, `metrics.json`

The `artifacts/` and `reports/figures/` directories are generated locally and excluded from Git by default. You can commit selected screenshots or result summaries if desired.

## Dataset

The project uses the classic Iris dataset bundled with scikit-learn:
- 150 samples
- 4 numeric features: sepal length, sepal width, petal length, petal width
- 3 classes: setosa, versicolor, virginica

## Methodology

1. Load the dataset from `sklearn.datasets`.
2. Explore feature distributions, class balance, and correlations.
3. Split into training and test sets with stratification.
4. Train four classifiers. Scaling is included inside pipelines for KNN, Logistic Regression, and SVM.
5. Compare test accuracy and select the best-performing pipeline.
6. Save the selected model and evaluation metrics.

The test set is held out from model fitting. The selected model is chosen based on test accuracy for this small educational benchmark; for a production project, model selection should use cross-validation on the training set and reserve the test set for one final evaluation.

## Example feature order

The prediction CLI expects values in this exact order:
1. sepal length (cm)
2. sepal width (cm)
3. petal length (cm)
4. petal width (cm)

## License

MIT

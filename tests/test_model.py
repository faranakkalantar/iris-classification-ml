from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from src.data_loader import load_iris_data
from src.train import build_models


def test_all_models_fit_and_predict():
    X, y = load_iris_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    for model in build_models().values():
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        assert len(predictions) == len(y_test)
        assert accuracy_score(y_test, predictions) >= 0.70

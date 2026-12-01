from src.data_loader import load_iris_data, load_iris_frame


def test_dataset_dimensions():
    X, y = load_iris_data()
    assert X.shape == (150, 4)
    assert len(y) == 150


def test_dataset_has_three_classes():
    _, y = load_iris_data()
    assert y.nunique() == 3


def test_no_missing_values():
    X, y = load_iris_data()
    assert X.isna().sum().sum() == 0
    assert y.isna().sum() == 0


def test_frame_contains_species_names():
    frame = load_iris_frame()
    assert "species" in frame.columns
    assert set(frame["species"].unique()) == {
        "setosa", "versicolor", "virginica"
    }

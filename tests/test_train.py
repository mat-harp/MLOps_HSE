import numpy as np
import pandas as pd
import pickle

from src.train import prepare_training_data, create_pipeline, save_model


def make_sample_data():
    """Создаёт маленький тестовый датасет без S3."""
    return pd.DataFrame({
        "listing_id": [1, 2, 3, 4],
        "snapshot_date": [
            "2026-03-01",
            "2026-03-02",
            "2026-06-01",
            "2026-06-02",
        ],
        "price": [100, 150, 200, 250],
        "latitude": [55.7, 55.8, 55.9, 56.0],
        "longitude": [37.5, 37.6, 37.7, 37.8],
        "accommodates": [2, 3, 4, 2],
        "bedrooms": [1, 1, 2, 1],
        "room_type": ["Private room", "Entire home", "Private room", "Entire home"],
        "property_type": ["Apartment", "Apartment", "House", "Apartment"],
    })


def test_prepare_training_data():
    df = make_sample_data()

    X, y = prepare_training_data(df)

    assert len(X) == 4
    assert len(y) == 4
    assert "price" not in X.columns
    assert "listing_id" not in X.columns
    assert "snapshot_date" not in X.columns


def test_create_pipeline_and_predict():
    df = make_sample_data()
    X, y = prepare_training_data(df)

    model = create_pipeline(X, n_estimators=10)
    model.fit(X, y)

    predictions = model.predict(X)

    assert len(predictions) == len(X)
    assert np.all(np.isfinite(predictions))



def test_save_and_load_model(tmp_path):
    df = make_sample_data()
    X, y = prepare_training_data(df)

    model = create_pipeline(X, n_estimators=10)
    model.fit(X, y)

    # Предсказания до сохранения
    predictions_before = model.predict(X)

    # Сохраняем модель во временный файл
    model_path = tmp_path / "model.pkl"
    save_model(model, model_path)

    # Загружаем модель обратно
    with open(model_path, "rb") as file:
        loaded_model = pickle.load(file)

    # Предсказания после загрузки
    predictions_after = loaded_model.predict(X)

    # Проверяем, что предсказания совпадают
    np.testing.assert_array_equal(
        predictions_before,
        predictions_after
    )
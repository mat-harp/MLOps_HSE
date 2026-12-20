
import numpy as np
from fastapi.testclient import TestClient

from src.api import create_app
from src.train import prepare_training_data, create_pipeline

from test_train import make_sample_data


def test_health():
    class FakeModel:
        def predict(self, X):
            return np.array([100.0] * len(X))

    app = create_app(model=FakeModel())
    client = TestClient(app)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_predict():
    df = make_sample_data()
    X, y = prepare_training_data(df)

    model = create_pipeline(X, n_estimators=10)
    model.fit(X, y)

    app = create_app(model=model)
    client = TestClient(app)

    listing = {
        "latitude": 55.7,
        "longitude": 37.5,
        "accommodates": 2,
        "bedrooms": 1,
        "neighbourhood_cleansed": "District A",
        "property_type": "Apartment",
        "room_type": "Private room"
    }

    response = client.post("/predict", json=listing)

    assert response.status_code == 200
    assert "predicted_price" in response.json()
    assert isinstance(response.json()["predicted_price"], float)

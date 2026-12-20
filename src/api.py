
import pickle
from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

MODEL_PATH = Path("/app/artifacts/model.pkl")


class Listing(BaseModel):
    latitude: float
    longitude: float
    accommodates: float
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: float | None = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


def load_model():
    """Загружает обученную модель из файла."""
    with open(MODEL_PATH, "rb") as file:
        return pickle.load(file)


def create_app(model=None):
    """Создаёт FastAPI-приложение."""
    app = FastAPI(title="Airbnb Price Prediction API")

    if model is None:
        model = load_model()

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/predict")
    def predict(listing: Listing):
        data = pd.DataFrame([listing.model_dump()])
        prediction = model.predict(data)[0]

        return {"predicted_price": round(float(prediction), 2)}

    return app


#app = create_app()

app = None


def initialize_app():
    global app
    app = create_app()
    return app

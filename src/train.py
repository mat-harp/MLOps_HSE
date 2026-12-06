
import os
import pickle
from pathlib import Path

import boto3
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Пути и настройки
S3_BUCKET = os.getenv("S3_BUCKET", "mlops26-course-bucket")
S3_KEY = os.getenv("S3_KEY", "prepared/listings.csv")

ARTIFACTS_DIR = Path("/app/artifacts")
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = ARTIFACTS_DIR / "model.pkl"


def load_data():
    """Загружает датасет из S3."""
    s3 = boto3.client(
        "s3",
        endpoint_url=os.getenv(
            "S3_ENDPOINT_URL",
            "https://storage.yandexcloud.net"
        ),
        aws_access_key_id=os.environ["KEY_ID"],
        aws_secret_access_key=os.environ["ACCESS_KEY"],
        region_name="ru-central1",
    )

    response = s3.get_object(Bucket=S3_BUCKET, Key=S3_KEY)
    return pd.read_csv(response["Body"])


def main():
    df = load_data()

    df["snapshot_date"] = pd.to_datetime(df["snapshot_date"])

    train_df = df[df["snapshot_date"].dt.month == 3].copy()
    val_df = df[df["snapshot_date"].dt.month == 6].copy()

    train_full = pd.concat([train_df, val_df])

    target = "price"
    drop_columns = ["price", "listing_id", "snapshot_date"]

    X_train = train_full.drop(columns=drop_columns)
    y_train = train_full[target]

    numeric_features = X_train.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features),
    ])

    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
        )),
    ])

    model.fit(X_train, y_train)

    with open(MODEL_PATH, "wb") as file:
        pickle.dump(model, file)

    print(f"Модель сохранена: {MODEL_PATH}")
    print(f"Количество обучающих строк: {len(train_full)}")


if __name__ == "__main__":
    main()

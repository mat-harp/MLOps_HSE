# MLOps: Airbnb Listing Price Prediction


## Структура проекта

```text
MLOps_HW/
├── .github/
│   └── workflows/
│       └── tests.yml          # CI
│
├── notebooks/
│   ├── 01_training.ipynb      # Обучение и исследование модели
│   ├── 02_pipeline.ipynb      # Предобработка данных и ML Pipeline
│   └── 03_mlflow.ipynb        # Логирование экспериментов с MLflow
│
├── src/
│   ├── train.py               # Подготовка данных, создание Pipeline и обучение
│   └── api.py                 # FastAPI
│
├── tests/
│   ├── test_train.py          # Тесты подготовки данных и обучения
│   └── test_api.py            # Тесты API
│
├── app.py                     # Streamlit-приложение
├── Dockerfile.train           # Docker-образ для обучения модели
├── Dockerfile.api             # Docker-образ для API
├── compose.yaml               # Конфигурация Docker Compose
├── requirements.txt           
├── .gitignore                 
└── README.md
```

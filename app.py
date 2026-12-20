
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st


st.set_page_config(
    page_title="Анализ результатов",
    layout="wide",
)

st.title("Анализ результатов")
st.write("Исследование датасета и сравнение предсказаний модели.")

# Загрузка основного датасета
st.header("1. Загрузка данных")

uploaded_file = st.file_uploader(
    "Загрузите CSV-файл с данными",
    type=["csv"],
    key="main_data",
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.metric("Количество объявлений", f"{len(df):,}".replace(",", " "))
    st.subheader("Первые строки")
    st.dataframe(df.head())

    st.subheader("Основная статистика")
    st.dataframe(df.describe(include="all").T)

    # Первый график: распределение цены
    if "price" in df.columns:
        st.subheader("Распределение цен")

        fig, ax = plt.subplots()
        df["price"].dropna().hist(bins=30, ax=ax)
        ax.set_xlabel("Цена")
        ax.set_ylabel("Количество объявлений")
        ax.set_title("Распределение цены")
        st.pyplot(fig)
        plt.close(fig)

    # Второй график: типы жилья
    category_column = (
        "room_type" if "room_type" in df.columns
        else "property_type" if "property_type" in df.columns
        else None
    )

    if category_column:
        st.subheader("Количество объявлений по типам")

        counts = df[category_column].value_counts().head(15)
        st.bar_chart(counts)

else:
    st.info("Загрузите CSV, чтобы посмотреть статистику и графики.")


# Сравнение предсказаний
st.header("2. Сравнение предсказаний модели")

st.write(
    "Загрузите две выборки: базовую и новую. "
    "Приложение сравнит распределения предсказанных цен."
)

baseline_file = st.file_uploader(
    "Базовая выборка (CSV)",
    type=["csv"],
    key="baseline",
)

new_file = st.file_uploader(
    "Новая выборка (CSV)",
    type=["csv"],
    key="new",
)

model_path = Path("artifacts/model.pkl")

uploaded_model = st.file_uploader(
    "Или загрузите обученную модель model.pkl",
    type=["pkl"],
)

model = None

try:
    if uploaded_model is not None:
        model = pickle.load(uploaded_model)
    elif model_path.exists():
        with open(model_path, "rb") as file:
            model = pickle.load(file)
except Exception as error:
    st.error(f"Не удалось загрузить модель: {error}")


if baseline_file is not None and new_file is not None:
    if model is None:
        st.warning(
            "Для сравнения предсказаний нужна обученная модель. "
            "Загрузи model.pkl."
        )
    else:
        try:
            baseline_df = pd.read_csv(baseline_file)
            new_df = pd.read_csv(new_file)

            baseline_predictions = model.predict(baseline_df)
            new_predictions = model.predict(new_df)

            st.subheader("Статистика предсказаний")

            col1, col2 = st.columns(2)

            with col1:
                st.write("Базовая выборка")
                st.metric(
                    "Средняя предсказанная цена",
                    f"{baseline_predictions.mean():.2f}",
                )

            with col2:
                st.write("Новая выборка")
                st.metric(
                    "Средняя предсказанная цена",
                    f"{new_predictions.mean():.2f}",
                )

            fig, ax = plt.subplots()

            ax.hist(
                baseline_predictions,
                bins=30,
                alpha=0.6,
                label="Базовая выборка",
            )
            ax.hist(
                new_predictions,
                bins=30,
                alpha=0.6,
                label="Новая выборка",
            )

            ax.set_xlabel("Предсказанная цена")
            ax.set_ylabel("Количество")
            ax.set_title("Сравнение распределений предсказаний")
            ax.legend()

            st.pyplot(fig)
            plt.close(fig)

        except Exception as error:
            st.error(f"Ошибка при сравнении выборок: {error}")

"""Локально: python -m streamlit run app.py"""
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.compose import TransformedTargetRegressor

BASE = Path(__file__).parent
RAW_COLUMNS = ["name", "year", "km_driven", "fuel", "seller_type",
               "transmission", "owner", "mileage", "engine", "max_power",
               "torque", "seats"]


def prepare_features(frame):
    """Пересчитывает производные признаки так же, как в ноутбуке (Часть 4)."""
    frame = frame.copy()

    # В CSV момент может прийти строкой вида "190Nm@ 2000rpm".
    if frame["torque"].dtype == object:
        extracted = frame["torque"].astype(str).str.extract(
            r"(\d+\.?\d*)\s*(?:Nm|kgm|kg-m)\s*@\s*(\d+)")
        frame["torque"] = pd.to_numeric(extracted[0], errors="raise")
        if "max_torque_rpm" not in frame:
            frame["max_torque_rpm"] = pd.to_numeric(extracted[1], errors="raise")

    # Если обороты не переданы, Pipeline заполнит их медианой из train.
    if "max_torque_rpm" not in frame:
        frame["max_torque_rpm"] = np.nan

    for column in ["year", "km_driven", "mileage", "engine", "max_power", "torque", "seats"]:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    if "max_torque_rpm" in frame:
        frame["max_torque_rpm"] = pd.to_numeric(frame["max_torque_rpm"], errors="raise")

    # Марка в name; полное название нужно для model_name.
    if "model_name" not in frame:
        frame["model_name"] = (frame["name"].str.lower().str.strip()
                               .str.split().str[:2].str.join(" "))
    frame["name"] = (frame["name"].str.lower().str.strip().str.split().str[0]
                     .replace({"land": "land rover"}))

    age = 2020 - frame["year"]
    frame["age_squared"] = age ** 2
    frame["power_squared"] = frame["max_power"] ** 2
    frame["power_age"] = frame["max_power"] * age
    frame["power_per_liter"] = (
        1000 * frame["max_power"] / frame["engine"].replace(0, np.nan)
    )
    frame["log_km"] = np.log1p(frame["km_driven"])
    return frame


st.set_page_config(page_title="Оценка автомобиля", layout="wide")
st.title("Оценка стоимости автомобиля")
st.caption("Исторические объявления индийского рынка. Цены в индийских рупиях (INR).")


@st.cache_resource
def load_model():
    with (BASE / "car_model.pickle").open("rb") as file:
        return pickle.load(file)


@st.cache_data
def load_data():
    return pd.read_csv(BASE / "eda_data.csv")


artifact = load_model()
model = artifact["model"]
data = load_data()
predict_tab, eda_tab, weights_tab = st.tabs(["Прогноз", "Данные", "Коэффициенты"])

with predict_tab:
    mode = st.radio("Способ ввода", ["Один автомобиль", "CSV-файл"], horizontal=True)
    if mode == "Один автомобиль":
        with st.form("car"):
            left, right = st.columns(2)
            with left:
                name = st.text_input("Марка и модель", "Maruti Swift Dzire VDI")
                year = st.number_input("Год выпуска", 1980, 2020, 2014)
                km = st.number_input("Пробег, км", 0, 3000000, 70000, step=1000)
                fuel = st.selectbox("Топливо", ["Diesel", "Petrol", "CNG", "LPG"])
                seller = st.selectbox("Продавец", ["Individual", "Dealer", "Trustmark Dealer"])
                transmission = st.selectbox("Коробка передач", ["Manual", "Automatic"])
            with right:
                owner = st.selectbox("Владелец", ["First Owner", "Second Owner", "Third Owner",
                                                   "Fourth & Above Owner", "Test Drive Car"])
                mileage = st.number_input("Экономичность, км/л (для газа км/кг)", 0.1, 60.0, 23.4)
                engine = st.number_input("Объём двигателя, см³", 100, 10000, 1248)
                power = st.number_input("Мощность, bhp", 1.0, 1500.0, 74.0)
                torque = st.number_input("Крутящий момент, Н·м", 1.0, 3000.0, 190.0)
                rpm = st.number_input("Верхняя граница оборотов макс. момента", 100, 10000, 2000)
                seats = st.selectbox("Число мест", [2, 4, 5, 6, 7, 8, 9, 10, 14], index=2)
            submitted = st.form_submit_button("Рассчитать цену")
        if submitted:
            row = prepare_features(pd.DataFrame([dict(
                name=name, year=year, km_driven=km, fuel=fuel,
                seller_type=seller, transmission=transmission, owner=owner,
                mileage=mileage, engine=engine, max_power=power,
                torque=torque, max_torque_rpm=rpm, seats=seats)]))
            prediction = model.predict(row[artifact["columns"]])[0]
            st.metric("Прогноз цены, INR", f"{prediction:,.0f}")
            if prediction < 0:
                st.warning("Линейная модель дала отрицательную цену: объект требует ручной оценки.")
    else:
        st.write("Обязательные колонки CSV:", ", ".join(RAW_COLUMNS))
        st.caption("Производные признаки (возраст, мощность на литр, модель и т.д.) "
                   "рассчитываются автоматически. Для точного прогноза укажите полное "
                   "название в `name` или готовую колонку `model_name`.")
        st.download_button("Скачать пример CSV", (BASE / "example_input.csv").read_bytes(),
                           "example_input.csv", "text/csv")
        uploaded = st.file_uploader("CSV с заголовками, разделитель — запятая", type="csv")
        if uploaded is not None:
            try:
                frame = pd.read_csv(uploaded)
                missing_raw = [c for c in RAW_COLUMNS if c not in frame.columns]
                if missing_raw:
                    st.error("Не хватает колонок: " + ", ".join(missing_raw))
                elif frame.empty:
                    st.error("CSV не содержит строк.")
                else:
                    frame = prepare_features(frame)
                    missing = set(artifact["columns"]) - set(frame.columns)
                    if missing:
                        st.error("Не хватает колонок: " + ", ".join(sorted(missing)))
                    else:
                        frame["predicted_price"] = model.predict(frame[artifact["columns"]])
                        st.dataframe(frame)
                        st.download_button("Скачать прогнозы",
                                           frame.to_csv(index=False).encode("utf-8-sig"),
                                           "predictions.csv", "text/csv")
            except (ValueError, TypeError, KeyError) as error:
                st.error(f"Не удалось обработать CSV: {error}")
    st.info("Оценка относится к рынку и периоду учебных данных. Новые марки и современные автомобили могут оцениваться неточно.")

with eda_tab:
    st.subheader("Обучающая выборка после удаления дублей")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(np.log1p(data.selling_price), bins=35, ax=axes[0])
    axes[0].set(xlabel="log(1 + цена)", title="Распределение цены")
    sns.scatterplot(data=data, x="year", y="selling_price", hue="transmission",
                    alpha=0.25, s=12, ax=axes[1])
    axes[1].set(yscale="log", title="Цена, год и коробка передач", ylabel="Цена, INR")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.write("У цены длинный правый хвост; у новых автомобилей цена обычно выше. Автоматы представлены в дорогом сегменте чаще.")
    st.dataframe(pd.read_csv(BASE / "model_metrics.csv"), hide_index=True)

with weights_tab:
    st.subheader(artifact["name"])
    pipeline = model.regressor_ if isinstance(model, TransformedTargetRegressor) else model
    weights = pd.Series(pipeline["ridge"].coef_, index=pipeline["prep"].get_feature_names_out())
    top = weights.loc[weights.abs().nlargest(20).index].sort_values()
    fig, ax = plt.subplots(figsize=(10, 7))
    top.plot.barh(ax=ax)
    ax.set(title="20 наибольших коэффициентов по модулю", xlabel="Коэффициент")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.write("Числовые признаки стандартизованы, OHE-признаки — индикаторы относительно базовой категории. Коэффициенты разных типов нельзя напрямую сравнивать как универсальную важность.")
    if isinstance(model, TransformedTargetRegressor):
        st.write("Коэффициенты описывают log(1 + цены), а не изменение цены в рупиях.")
    st.write("Коррелированные и производные признаки затрудняют интерпретацию; коэффициенты не доказывают причинность.")

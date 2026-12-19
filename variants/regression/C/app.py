from io import BytesIO
from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st


def predict_csv(content, model, fields, sep=","):
    key = fields["key"]
    numbers = fields["numbers"]
    features = numbers + fields["categories"]
    df = pd.read_csv(BytesIO(content), sep=sep, dtype=str, na_values=["?"], encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    missing = [col for col in [key] + features if col not in df]
    if missing:
        raise ValueError("Нет полей " + ", ".join(missing) + ". Проверьте разделитель.")
    if df.empty or df[key].fillna("").str.strip().eq("").any():
        raise ValueError(f"Нужны строки с заполненным {key}.")
    for col in numbers:
        df[col] = pd.to_numeric(df[col].str.replace(",", ".", regex=False))
    if df[features].isna().all(axis=1).any():
        raise ValueError("Есть строка без признаков.")

    result = df[[key]].copy()
    result["predict"] = model.predict(df[features])
    return result


if __name__ == "__main__":
    folder = Path(__file__).parent
    fields = json.loads((folder / "fields.json").read_text(encoding="utf-8"))
    model = joblib.load(folder / "model.joblib")
    inputs = [fields["key"]] + fields["numbers"] + fields["categories"]
    page = st.sidebar.radio("Раздел", ["О проекте", "Получить прогноз"])
    if page == "О проекте":
        st.title("Срок доставки")
        st.write("По маршруту, прогнозу дождя и транспорту модель оценивает продолжительность поездки в минутах.")
        st.write("Целевое поле", fields["target"])
        st.write("Входные признаки", ", ".join(inputs[1:]))
        algorithm = type(model.named_steps["model"]).__name__
        descriptions = {
            "Ridge": "Коэффициенты линейной модели сглажены L2-регуляризацией. Взвешенная сумма признаков и свободный член дают время в минутах.",
            "DecisionTreeRegressor": "Дерево делит маршруты по признакам и возвращает среднее время в выбранном листе.",
            "RandomForestRegressor": "Лес усредняет оценки времени, полученные от отдельных деревьев."
        }
        st.subheader(algorithm)
        st.write(descriptions.get(algorithm, "Описание алгоритма добавьте перед показом."))
        st.caption("Пропуски и категории обрабатываются так же, как при обучении.")
    else:
        st.title("Получить прогноз")
        st.write("Загрузите CSV в UTF-8. Пример заголовка")
        sep = st.selectbox("Разделитель", [",", ";", "$", "\t"], format_func=lambda x: "Табуляция" if x == "\t" else x)
        st.code(sep.join(inputs), language="text")
        upload = st.file_uploader("Входной файл", type="csv")
        if upload is not None:
            try:
                result = predict_csv(upload.getvalue(), model, fields, sep)
            except ValueError as error:
                st.error(str(error))
                st.stop()
            st.success(f"Получено прогнозов {len(result)}")
            st.dataframe(result.head(12), hide_index=True)
            csv = result.to_csv(index=False).encode("utf-8-sig")
            st.download_button("Скачать predictions.csv", csv, "predictions.csv", "text/csv")

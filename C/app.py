from io import StringIO
from pathlib import Path
from statistics import mode

import joblib
import pandas as pd
import streamlit as st


axes = [f"{sensor}_{axis}" for sensor in ["lw", "lh", "la", "ra"] for axis in "xyz"]


def predict_csv(content, model, per_person=False, demo=False):
    if model is None and not demo:
        raise ValueError("Подключите модель или включите заглушку.")

    text = content.decode("utf-8-sig")
    header = text.partition("\n")[0]
    sep = ","
    if "$" in header:
        sep = "$"
    elif ";" in header:
        sep = ";"
    data = pd.read_csv(StringIO(text), sep=sep, dtype=str, keep_default_na=False, skipinitialspace=True)
    data.columns = data.columns.str.strip()
    names = header.strip().split(sep)
    if len(names) != len(set(names)):
        raise ValueError("В заголовке повторяются имена столбцов.")

    features = axes if demo else list(model.feature_names_in_)
    missing = [col for col in ["subj_id", *features] if col not in data]
    if missing:
        raise ValueError("Отсутствуют столбцы: " + ", ".join(missing))
    if data.empty or data["subj_id"].str.strip().eq("").any():
        raise ValueError("Нужны строки измерений с заполненным subj_id.")

    raw = data[features].replace(["", "NaN", "nan", "NA", "N/A", "null"], None)
    try:
        x = raw.astype(float)
    except ValueError:
        raise ValueError("В показаниях датчиков нужны числа с точкой или пустые поля.")
    if x.isin([float("inf"), -float("inf")]).any().any():
        raise ValueError("В показаниях датчиков есть бесконечные значения.")
    if x.isna().all(axis=1).any():
        raise ValueError("Есть строка без показаний датчиков.")

    result = data[["subj_id"]].copy()
    result["predict"] = "walking" if demo else model.predict(x)
    if per_person:
        result = result.groupby("subj_id", sort=False, as_index=False)["predict"].agg(mode)
    return result


if __name__ == "__main__":
    st.set_page_config(page_title="Профиль активности")
    st.sidebar.title("Профиль активности")
    page = st.sidebar.radio("Раздел", ["О проекте", "Получить прогноз"])

    path = Path(__file__).with_name("model.joblib")
    model = joblib.load(path) if path.exists() else None
    demo = False
    if model is None:
        demo = st.sidebar.checkbox("Включить демонстрационную заглушку")
        if demo:
            st.warning("Заглушка возвращает walking для любой записи.")
        else:
            st.info("Положите model.joblib рядом с app.py или включите заглушку.")

    if page == "О проекте":
        st.title("Как определить вид активности")
        st.write("Четыре датчика на левом запястье, левом бедре и обеих лодыжках измеряют ускорение по осям X, Y и Z. В одной строке 12 показаний в единицах g.")
        st.write("Модель различает ходьбу, спуск по лестнице, вождение и прочую активность.")
        if model is not None:
            algorithm = type(model.named_steps["model"]).__name__
            descriptions = {
                "LogisticRegression": "Логистическая регрессия взвешивает показания датчиков для каждого класса и выбирает наиболее вероятный.",
                "KNeighborsClassifier": "Метод ближайших соседей ищет похожие измерения в обучающей выборке. По их меткам он определяет вид активности.",
                "RandomForestClassifier": "В случайном лесе каждое дерево оценивает вероятности классов. Лес выбирает класс с самой высокой средней вероятностью."
            }
            st.subheader(algorithm)
            st.write(descriptions[algorithm])
            st.caption("Пропуски заполняются медианами обучающей выборки. ID нужен только для подписи результата.")
        st.info("Для загрузки CSV выберите «Получить прогноз» в меню слева.")

    else:
        st.title("Получить прогноз")
        st.write("Загрузите CSV в UTF-8. Разделитель — запятая, $ или точка с запятой.")
        st.code(",".join(["subj_id", *axes]), language="text")
        per_person = st.checkbox("Одна строка на человека")
        if per_person:
            st.caption("Для каждого ID останется самый частый прогноз. При равенстве частот берётся первый из лидеров.")
        upload = st.file_uploader("Файл измерений", type="csv")
        if upload is not None:
            try:
                result = predict_csv(upload.getvalue(), model, per_person, demo)
            except ValueError as error:
                st.error(str(error))
                st.stop()

            st.success(f"Строк: {len(result)}. Участников: {result['subj_id'].nunique()}.")
            st.dataframe(result.head(10), hide_index=True)
            csv = result.to_csv(index=False).encode("utf-8-sig")
            st.download_button("Скачать predictions.csv", csv, "predictions.csv", "text/csv")

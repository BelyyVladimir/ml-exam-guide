import csv
from io import StringIO
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


MODEL_PATH = Path(__file__).with_name("model.joblib")
AXES = [f"{sensor}_{axis}" for sensor in ("lw", "lh", "la", "ra") for axis in "xyz"]
EXPLANATIONS = {
    "LogisticRegression": "Логистическая регрессия складывает признаки с обученными весами для каждого класса и выбирает класс с самой высокой оценкой.",
    "KNeighborsClassifier": "Метод ближайших соседей находит похожие измерения в обучающей выборке. Голоса этих соседей определяют прогноз.",
    "RandomForestClassifier": "Случайный лес объединяет деревья решений. Каждое дерево оценивает вероятности классов. Побеждает класс с наибольшей средней вероятностью.",
}


def read_input(content, columns):
    text = content.decode("utf-8-sig")
    separator = max([",", "$", ";"], key=text.partition("\n")[0].count)
    reader = csv.reader(StringIO(text), delimiter=separator, strict=True)
    names = [name.strip() for name in next(reader, [])]
    if not names or "" in names or len(set(names)) != len(names):
        raise ValueError("Нужна строка заголовков без пустых и повторяющихся имён.")
    missing = [name for name in ["subj_id", *columns] if name not in names]
    if missing:
        raise ValueError("Отсутствуют столбцы: " + ", ".join(missing))
    rows = []
    for i, row in enumerate(reader, 2):
        if not row:
            continue
        if len(row) != len(names):
            raise ValueError(f"Строка {i}. Ожидалось полей: {len(names)}, получено: {len(row)}.")
        rows.append(row)
    if not rows:
        raise ValueError("После заголовка нет измерений.")
    data = pd.DataFrame(rows, columns=names)
    if data["subj_id"].str.strip().eq("").any():
        raise ValueError("Заполните subj_id в каждой записи.")
    x = pd.DataFrame(index=data.index)
    for col in columns:
        raw = data[col].str.strip().replace(["", "NaN", "nan", "NA", "N/A", "null"], np.nan)
        x[col] = pd.to_numeric(raw, errors="coerce")
        bad = raw.notna() & (x[col].isna() | np.isinf(x[col]))
        if bad.any():
            raise ValueError(f"Запись {bad.idxmax() + 1}, поле {col}. Введите конечное число с точкой или оставьте пропуск.")
    if x.isna().all(axis=1).any():
        raise ValueError("Есть запись без единого показания датчиков.")
    return data["subj_id"], x


def majority(values):
    counts = values.value_counts()
    leaders = counts[counts == counts.max()].index
    return values[values.isin(leaders)].iloc[0]


def predict_csv(content, model, per_person=False, demo=False):
    if model is None and not demo:
        raise ValueError("Сначала подключите модель или включите заглушку.")
    columns = AXES if model is None else list(model.feature_names_in_)
    ids, x = read_input(content, columns)
    labels = "walking" if model is None else model.predict(x)
    result = pd.DataFrame({"subj_id": ids, "predict": labels})
    if per_person:
        result = result.groupby("subj_id", sort=False, as_index=False)["predict"].agg(majority)
    return result


def main():
    st.set_page_config(page_title="Профиль активности", page_icon="📈")
    st.sidebar.title("Профиль активности")
    page = st.sidebar.radio("Раздел", ["О проекте", "Получить прогноз"])
    model = None
    demo = False
    if MODEL_PATH.is_file():
        try:
            model = joblib.load(MODEL_PATH)
            algorithm = type(model.named_steps["model"]).__name__
            if set(model.feature_names_in_) != set(AXES) or algorithm not in EXPLANATIONS:
                raise ValueError("Проверьте 12 осей и тип классификатора в модуле В.")
        except Exception as error:
            st.error(f"Не удалось подключить model.joblib. Проверьте файл и версии библиотек. {error}")
            return
    else:
        demo = st.sidebar.checkbox("Включить демонстрационную заглушку")
        if demo:
            st.warning("Демонстрация. Заглушка всегда выдаёт walking независимо от значений.")
        else:
            st.warning("Поместите model.joblib рядом с app.py или включите заглушку в боковой панели.")

    if page == "О проекте":
        st.title("Как определить вид активности")
        st.write("Четыре акселерометра измеряют ускорение по осям X, Y, Z на левом запястье, левом бедре и обеих лодыжках. Одна строка содержит 12 показаний в единицах g и идентификатор участника.")
        st.write("После исключения подъёма по лестнице остаются ходьба, спуск по лестнице, вождение и прочая активность.")
        if model is not None:
            st.subheader(algorithm)
            st.write("Сохранённый конвейер обрабатывает пропуски и применяет преобразования из обучения. Идентификатор нужен только для подписи результата.")
            st.write(EXPLANATIONS[algorithm])
            st.caption("Классы модели · " + " · ".join(map(str, model.classes_)))
        st.info("Выберите «Получить прогноз» в боковой панели, загрузите CSV и скачайте заключение.")
        return

    st.title("Получить прогноз")
    st.write("CSV в UTF-8. Разделитель — запятая, $ или точка с запятой. Дробная часть отделяется точкой. Лишние поля, включая activity, игнорируются.")
    st.code(",".join(["subj_id", *AXES]), language="text")
    per_person = st.checkbox("Одна строка на человека")
    if per_person:
        st.caption("Выбирается самый частый прогноз участника. При равенстве побеждает первый из лидеров по порядку записей.")
    else:
        st.caption("Одна строка на измерение. Повторы идентификаторов и порядок записей сохраняются.")
    upload = st.file_uploader("Загрузите файл измерений", type=["csv"])
    if upload is None:
        return
    try:
        result = predict_csv(upload.getvalue(), model, per_person, demo)
    except UnicodeDecodeError:
        st.error("Пересохраните файл в кодировке UTF-8.")
        return
    except (ValueError, csv.Error) as error:
        st.error(str(error))
        return
    st.success(f"Заключение готово. Строк: {len(result)}. Участников: {result['subj_id'].nunique()}.")
    st.download_button("Скачать predictions.csv", result.to_csv(index=False).encode("utf-8-sig"), "predictions.csv", "text/csv")
    st.dataframe(result.head(10), hide_index=True)


if __name__ == "__main__":
    main()

# Модуль С. Профиль активности

> Открой тетрадку в папке `C`. Из модуля В нужны `B/result/model.joblib` и `B/result/example.csv`. Для сдачи сохрани отчёт под именем `Report_12.ipynb` со своим номером места.

## 3.1. Приложение

Для прогноза использую модель из модуля В. Вместе с ней сохранены параметры обработки данных, поэтому в приложение можно загрузить исходные измерения.

> Первая ячейка копирует модель в папку приложения. Если ты уже положил туда `model.joblib`, оставь только `import joblib` и последние две строки. Загружай только свою модель.
>
> Если не успел сохранить модель, по условию можно использовать заглушку. Пропусти две первые ячейки и начни с `%%writefile app.py` в папке без `model.joblib`. Для демонстрации включи заглушку в меню приложения. В отчёте укажи, что она всегда возвращает `walking` и служит только для проверки работы интерфейса.

```python
from shutil import copy
import joblib

copy("../B/result/model.joblib", "model.joblib")
model = joblib.load("model.joblib")
model.named_steps["model"]
```

Сначала получу прогноз для нескольких наблюдений, чтобы потом сравнить его с ответом приложения.

```python
import pandas as pd

example = pd.read_csv("../B/result/example.csv", dtype={"subj_id": str})
expected = example[["subj_id"]].copy()
expected["predict"] = model.predict(example[model.feature_names_in_])
expected
```

> `model.feature_names_in_` хранит названия столбцов в порядке обучения. В нашем варианте это 12 осей. Колонка `subj_id` нужна для вывода результата. Если названия полей в твоём варианте отличаются, сверь список `axes` в приложении и пример заголовка на странице загрузки.

У одного человека могут быть наблюдения и во время ходьбы, и во время вождения. Поэтому обычно сохраняю отдельный прогноз для каждой строки. Если нужен один ответ на человека, выбираю самый частый класс для его ID. При равной частоте беру тот из них, который встретился раньше.

> В тетрадке выполни блок целиком. Команда `%%writefile app.py` создаст или перезапишет файл рядом с тетрадкой. Если правишь `app.py` прямо в VS Code, пропусти эту ячейку или перенеси в неё свои изменения перед повторным запуском. В сам файл `app.py` первая строка с `%%writefile` не входит.

```python
%%writefile app.py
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
```

> **Запуск.** Открой в VS Code «Терминал → Создать терминал». Если в терминале уже выбрано окружение проекта, из папки с каталогами `A`, `B`, `C` выполни команду ниже. Если находишься в `C`, оставь в конце только `app.py`.
>
> ```powershell
> python -m streamlit run C/app.py
> ```
>
> В Windows из корня репозитория можно указать Python напрямую.
>
> ```powershell
> .\.venv\Scripts\python.exe -m streamlit run .\C\app.py
> ```
>
> Если браузер не открылся, перейди по ссылке `Local URL` из терминала. Оставь его открытым до конца показа. Для остановки нажми Ctrl+C.

> **Проверка.** Сразу собирай слайды по таблице в 3.2. На странице «О проекте» сравни название модели с первой ячейкой. Перейди в «Получить прогноз» и загрузи `B/result/example.csv` без флажка «Одна строка на человека». Скачай `predictions.csv` и открой в текстовом редакторе. Убедись, что первая строка — `subj_id,predict`. Сравни прогнозы и порядок ID с таблицей `expected`. В основном варианте из 12 измерений получается 12 строк. Включи флажок и проверь, что осталось 7 участников.
>
> При заглушке вместо примера из В можно загрузить `input/data_prep.csv`. У каждой строки должен быть один и тот же ответ.
>
> Хочешь сверить все строки сразу — скопируй скачанный файл в `C/predictions.csv` и выполни дополнительную ячейку ниже в режиме с моделью. Значение `True` означает, что данные совпали. При `False` проверь, что загрузил именно `example.csv` и скачал результат до включения группировки.
>
> ```python
> received = pd.read_csv("predictions.csv", dtype={"subj_id": str})
> received.equals(expected)
> ```

## 3.2. Презентация

В `slides.pptx` показаны обе страницы приложения, загрузка измерений и полученный CSV.

> Создай в PowerPoint или Impress презентацию минимум из четырёх слайдов. На каждый слайд вставь крупный скриншот соответствующего окна. В Windows выдели область через Win+Shift+S и вставь её на слайд через Ctrl+V.
>
> | Слайд | Что показать |
> |---|---|
> | 1. Данные и модель | «О проекте» с описанием датчиков, классов и принципа работы выбранной модели. При заглушке оставь видимым предупреждение. |
> | 2. Получение прогноза | Страница «Получить прогноз» с форматом данных и полем загрузки до выбора файла. |
> | 3. Загрузка измерений | Имя загруженного CSV, число строк, прогнозы и кнопка скачивания. |
> | 4. Заключение | Скачанный файл, открытый в текстовом редакторе или Excel. Должны быть видны оба заголовка и несколько строк. |
>
> Сохрани `slides.pptx` рядом с `app.py` в папке `C`. Проверь, что текст читается в режиме показа. Если используешь разрешённый формат `.ppt`, поменяй расширение в отчёте и последней ячейке.

## 3.3. Итоги работы

> Ниже пример для основного варианта. Сверь числа с разделами 1.3, 2.5 и своим файлом из приложения. Если начинал В с `data_prep.csv`, укажи это и подставь свою модель и метрики. Если использовал заглушку, замени вывод о прогнозах описанием её ограничения и убери модель из списка файлов в тексте.

После удаления подъёма по лестнице и одного дубля осталось 3 499 наблюдений. В обучающую выборку вошли 25 человек, в тестовую — 7 других участников. Так можно оценить, насколько хорошо модель распознаёт движения людей, которых не было в обучающей выборке.

Из трёх моделей лучший F1 macro на тесте получил случайный лес — 0,8973. Взвешенная точность составила 0,8952. Чаще всего модель принимала прочую активность за ходьбу. Так произошло в 39 случаях из 234.

В контрольном файле было 12 наблюдений для 7 человек. Приложение вернуло 12 прогнозов в исходном порядке. В файле `predictions.csv` два столбца — идентификатор участника `subj_id` и прогноз `predict`. Результаты совпали с прямым вызовом модели.

Архив `data.zip` содержит код приложения `app.py`, модель `model.joblib`, список библиотек `requirements.txt` и презентацию `slides.pptx`.

> Выполни последнюю ячейку после сохранения слайдов. При запуске из пустого проекта без `requirements.txt` возьми его из корня репозитория или убери строку с этим файлом из кода. По условию обязательны исходник и презентация.

```python
from pathlib import Path
from zipfile import ZipFile

if Path("slides.pptx").is_file():
    with ZipFile("data.zip", "w") as archive:
        archive.write("app.py")
        archive.write("slides.pptx")
        archive.write("../requirements.txt", "requirements.txt")
        if Path("model.joblib").is_file():
            archive.write("model.joblib")
        print(archive.namelist())
else:
    print("Сохрани slides.pptx рядом с app.py и повтори эту ячейку.")
```

> Проверь состав архива в выводе последней ячейки. Если видишь напоминание про презентацию, архив не обновился. Для сдачи нужны два отдельных файла в папке `C` — `data.zip` и выполненная тетрадка `Report_12.ipynb` со своим номером места.

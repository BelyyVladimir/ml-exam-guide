# Модуль С. Приложение и итоговый отчёт

> **Подсказка.** Открой `C/Report_C.ipynb` и сохрани рабочую копию в той же папке под именем `Report_12.ipynb` для места № 12. Поставь свой номер. Открой тетрадку в Jupyter и выполняй ячейки сверху вниз. Вручную копируй пояснения в Markdown, Python в Code. Команды PowerShell запускай в отдельном терминале. Перед сдачей удали подсказки, заполни квадратные скобки и сохрани результаты выполнения.

> **Подсказка.** Сдать нужно два файла в папке С. В `data.zip` войдут исходник приложения, презентация, список библиотек и обученная модель при наличии. Рядом останется `Report_12.ipynb` с итогами **всех трёх модулей**. Архивы одноимённые, держи результаты А, В и С в разных папках.

## 3.1. Приложение «Профиль активности»

### Подключение модели

Приложение определяет вид физической активности по измерениям четырёх акселерометров. Входом служит файл CSV. Заключение связывает идентификатор участника `subj_id` с прогнозом `predict`. Поле `activity` при прогнозировании не используется.

> **Подсказка.** В первой ячейке меняй только пути и режим. `SOURCE` указывает на полный конвейер из пункта 2.6. Если файл уже в папке С, задай `SOURCE = Path("model.joblib")`. `SAMPLE` указывает на файл измерений для проверки. `REQUIREMENTS` указывает на файл зависимостей проекта. Пути считаются от тетрадки в `C/`. Проверь путь перед копированием. Ячейка обновит локальную копию модели.

> **Подсказка.** Если модель в В сохранить не удалось, модуль С разрешает константную заглушку. Только в этом случае поставь `DEMO = True` и работай в папке С без `model.joblib`. В приложении отдельно включи заглушку в боковой панели. Во всех выводах явно укажи, что `walking` возвращается для любой записи. Для обычной сдачи оставь `False`. Загружай через `joblib` только сохранённый тобой файл.

```python
from pathlib import Path
from shutil import copy2
import runpy
import sys
import joblib
import pandas as pd

SOURCE = Path("../B/result/model.joblib")
SAMPLE = Path("../B/result/example.csv")
REQUIREMENTS = Path("../requirements.txt")
DEMO = False

MODEL = Path("model.joblib")
RESULT = Path("result")
print("Рабочая папка", Path.cwd())

if DEMO:
    if MODEL.exists():
        raise ValueError("В папке уже есть модель. Проверьте DEMO и рабочую папку.")
    model = None
    print("Режим заглушки, константа walking")
else:
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Проверьте путь к модели из В: {SOURCE.resolve()}")
    if SOURCE.resolve() != MODEL.resolve():
        copy2(SOURCE, MODEL)
    model = joblib.load(MODEL)
    print("Алгоритм", type(model.named_steps["model"]).__name__)
    print("Вход", list(model.feature_names_in_))
    print("Классы", list(model.classes_))

RESULT.mkdir(exist_ok=True)
```

> **Проверка.** В обычном режиме выведены название классификатора, 12 осей и 4 класса. Если видишь `AttributeError` для `named_steps` или `feature_names_in_`, проверь, что в В сохранён весь `Pipeline` с этапом `model`. Если модель обучалась в другом окружении, запускай приложение с теми же версиями библиотек.

### Исходный код и логика прогноза

На странице «О проекте» приведены сведения о датчиках, классах и принципе работы выбранного алгоритма. На странице «Получить прогноз» приложение проверяет структуру CSV, выбирает признаки в порядке обучения и передаёт их сохранённому конвейеру. Числовые пропуски обрабатываются по параметрам, полученным при обучении. Пустой идентификатор, пропущенная колонка, нечисловое показание или запись без единого измерения вызывают сообщение об ошибке.

По умолчанию каждой записи соответствует один прогноз в исходном порядке. Один человек может выполнять разные действия. Для сводного заключения по участнику доступен режим «Одна строка на человека». Он возвращает наиболее частый прогноз для каждого `subj_id`. При равной частоте выбирается первый из лидирующих классов по порядку наблюдений.

> **Подсказка.** Если работаешь в тетрадке, скопируй **всю** следующую ячейку с первой строки `%%writefile app.py` и выполни её. Она запишет исходный код на диск. Если файл уже есть, команда перезапишет его. В редакторе обычного файла `app.py` первую строку с `%%writefile` нужно пропустить. Если уже редактировал приложение в файле, пропусти эту ячейку или перенеси правки в неё до повторного запуска.

> **Подсказка.** Для этого варианта исходник готов. Для другого варианта сверь `MODEL_PATH`, список осей `AXES`, названия входных полей, классы и пояснение модели в `EXPLANATIONS`. Если в В изменилось имя последнего шага, замени ключ `"model"` в исходнике и в проверках тетрадки. Таблица `activity` для работы приложения не нужна.

```python
%%writefile app.py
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
```

### Контрольный пример

> **Подсказка.** Следующая ячейка проверяет ту же функцию, которая вызывается при загрузке файла. Сначала ищет `example.csv` из В. Если его нет, создаёт `result/demo.csv` с тремя искусственными наблюдениями и повтором `001`. По ним можно проверить формат и сохранение нулей. Для оценки качества используй результаты В. Файл `result/bad.csv` нужен для отдельного теста ошибки.

```python
app = runpy.run_path("app.py")
if not SAMPLE.is_file():
    SAMPLE = RESULT / "demo.csv"
    demo_data = pd.DataFrame({"subj_id": ["001", "002", "001"]})
    for i, col in enumerate(app["AXES"]):
        demo_data[col] = [i / 10, -i / 10, (i + 1) / 10]
    demo_data.to_csv(SAMPLE, index=False)

content = SAMPLE.read_bytes()
columns = app["AXES"] if DEMO else list(model.feature_names_in_)
ids, x = app["read_input"](content, columns)
expected = app["predict_csv"](content, model, demo=DEMO)
summary = app["predict_csv"](content, model, per_person=True, demo=DEMO)
direct = ["walking"] * len(x) if DEMO else model.predict(x).tolist()

assert list(expected.columns) == ["subj_id", "predict"]
assert expected["subj_id"].tolist() == ids.tolist()
assert expected["predict"].tolist() == direct
assert summary["subj_id"].tolist() == ids.drop_duplicates().tolist()
assert not expected.isna().any().any()
pd.DataFrame({"subj_id": ["001"]}).to_csv(RESULT / "bad.csv", index=False)

print("Файл для загрузки", SAMPLE.resolve())
print("Наблюдений", len(expected), "Участников", len(summary))
print(f'& "{sys.executable}" -m streamlit run "{Path("app.py").resolve()}"')
display(expected.head())
```

> **Проверка.** В таблице ровно две колонки. Строк столько же, сколько наблюдений во входном файле. Если для демонстрации загружаешь исходный `data.csv`, учитывай, что модель знает только четыре класса. Для подъёма по лестнице она тоже выдаст один из этих классов. Для демонстрации предпочтителен `example.csv` из В.

### Запуск и проверка двух страниц

> **Подсказка.** Скопируй строку, начинающуюся с `&`, из вывода выше в **PowerShell**. В ней уже указаны точные пути к интерпретатору тетрадки и приложению. Из корня проекта в Windows с готовой `.venv` подойдёт и команда ниже. Выбери один способ запуска.

```powershell
.\.venv\Scripts\python.exe -m streamlit run .\C\app.py
```

> **Подсказка.** Оставь терминал открытым до завершения демонстрации. Если браузер не открылся, перейди по адресу `Local URL` из терминала. Обычно это `http://localhost:8501`. Для остановки нажми `Ctrl+C` в терминале. При ошибке `No module named streamlit` установи зависимости из корневого `requirements.txt` в окружение тетрадки и проверь путь в команде.

> **Подсказка.** Первые четыре состояния нужны для презентации. Сохраняй изображения по ходу проверки через `Win+Shift+S` и вставляй на слайды по пункту 3.2.
>
> 1. Открой «О проекте». Сверь название модели и классы с первой ячейкой. При заглушке поставь флажок в боковой панели и оставь предупреждение видимым.
> 2. Перейди в «Получить прогноз». До загрузки файла должны быть видны требуемые поля и область выбора CSV.
> 3. Оставь режим «Одна строка на человека» выключенным. Загрузи файл по пути из строки «Файл для загрузки». Дождись сообщения о числе строк и таблицы. Нажми «Скачать predictions.csv».
> 4. Открой скачанный `predictions.csv` в текстовом редакторе. Первая строка должна быть `subj_id,predict`. При открытии в Excel через «Данные → Из текста/CSV» укажи разделитель «запятая» и текстовый тип идентификаторов.
> 5. Скопируй скачанный файл в `C/result/predictions.csv`. Если браузер добавил к имени `(1)`, укажи актуальное имя в `DOWNLOADED`. Выполни проверку ниже.
> 6. Включи режим «Одна строка на человека». Число строк должно совпасть с числом уникальных ID. Затем загрузи `C/result/bad.csv`. Должно появиться сообщение об отсутствующих столбцах. Верни корректный CSV.

```python
DOWNLOADED = RESULT / "predictions.csv"
if DOWNLOADED.is_file():
    received = pd.read_csv(DOWNLOADED, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    pd.testing.assert_frame_equal(received, expected.astype(str), check_dtype=False)
    print("Проверены заголовки, порядок ID и прогнозы. Строк", len(received))
    display(received.head())
else:
    print("Скачайте CSV в режиме по наблюдениям и повторите ячейку", DOWNLOADED.resolve())
```

> **Проверка.** Сообщение о скачивании означает, что сравнение ещё не выполнено. При `AssertionError` проверь имя и дату файла в «Загрузках», исходный CSV и положение флажка. Для сравнения бери результат приложения из С. Файл `predictions.csv` из В решает задачу оценки модели и может иметь другую структуру.

> **Подсказка.** После проверки замени скобки в следующем абзаце. Для заглушки укажи вместо оценки модели, что все строки получили константу `walking` и проверялась только работа интерфейса и выгрузки.

Контрольный файл содержит [число] наблюдений для [число] участников. В заключении [число] строк с полями `subj_id` и `predict`. Сравнение с прямым вызовом модели показало [результат]. При загрузке файла без столбцов датчиков приложение [реакция].

## 3.2. Презентация с четырьмя экранами

В презентации [имя файла] представлено [число] слайдов. Показаны [перечисли состояния приложения и результат].

> **Подсказка.** Создай пустую презентацию PowerPoint. Используй формат 16:9 и макет «Только заголовок». На каждом слайде оставь короткий заголовок, крупное изображение реального окна и при необходимости одну строку результата. Вставляй изображение прямо на слайд. Проверь, что видны тексты кнопок, имена полей и содержимое выходного файла. Путь пользователя и посторонние вкладки можно обрезать.
>
> | № | Заголовок слайда | Что должно попасть в кадр |
> |---|---|---|
> | 1 | Данные и модель | Вкладка «О проекте», расположение датчиков, четыре класса, название и принцип работы текущей модели либо предупреждение о заглушке |
> | 2 | Запрос прогноза | Вкладка «Получить прогноз» до загрузки, формат CSV и поле выбора файла |
> | 3 | Обработка измерений | Имя загруженного файла, подтверждение обработки, число записей и кнопка скачивания |
> | 4 | Заключение в CSV | Именно открытый скачанный файл с `subj_id,predict` и несколькими строками данных |
>
> Сохрани файл через «Файл → Сохранить как» под именем `slides.pptx` в `C/` рядом с `app.py`. Если работаешь в LibreOffice Impress, выбери формат PowerPoint `.pptx`. Проверь, что нет двойного расширения `.pptx.pptx`.

> **Проверка.** Открой презентацию в режиме показа. Должны быть различимы четыре состояния. Для последнего слайда требуется файл, открытый отдельно от браузера с приложением. Если используется заглушка, подпиши это на слайдах. Задание допускает и `.ppt`, ячейка ниже проверяет структуру именно `.pptx`.

## 3.3. Итоговый отчёт и архив

> **Подсказка.** Заполни три абзаца по фактическим результатам. Для А возьми размеры таблиц и число участников из 1.3–1.5. Для В возьми результаты 2.2–2.5. Для С используй число прогнозов и итоги сверки из 3.1. Оставь только выполненные действия. Если В использовал резервный набор, явно назови `data_prep.csv`. Если дообучить модель не получилось, опиши ограничение и режим заглушки.

### Итоги по модулям

**А. Подготовка данных.** Исходные данные содержали [число] наблюдений. После исключения подъёма по лестнице и устранения [число] точных дублей осталось [число] записей четырёх классов. В обучающей выборке [число] участников, в тестовой [число]. Пересечение по `subj_id` составляет [число]. Такое разделение позволяет проверить распознавание активности у новых участников. Для обработки пропусков применён [метод и основание выбора].

**В. Анализ и классификация.** Для изучения связей между осями использованы коэффициенты Пирсона, Спирмена и Кендалла. Наиболее выраженная связь наблюдается между [поля и коэффициент]. По значениям ANOVA F и взаимной информации существенные различия между классами отражают [признаки]. Параметры трёх классификаторов подобраны с помощью групповой кросс-валидации на пяти разбиениях. На отложенной выборке по F1 macro выбран [алгоритм] с результатом [значение]. Взвешенная точность составила [значение], F1 weighted [значение]. ROC-кривые показывают [для какого класса различение лучше или хуже и его AUC]. Основное ограничение модели — [наблюдаемая ошибка или ограничение данных].

**С. Заключение.** Приложение принимает CSV с идентификатором участника и показаниями датчиков. Для [число] наблюдений получено [число] прогнозов. Выходной файл содержит поля `subj_id` и `predict`. [Результат проверки файла и обработки ошибок.] Применение решения ограничено четырьмя изученными классами активности.

### Содержимое архива

В `data.zip` входят исходный код `app.py`, зависимости `requirements.txt`, презентация `slides.pptx` и сохранённый конвейер `model.joblib`. Отчёт `Report_[N].ipynb` предоставляется отдельно.

> **Подсказка.** Исправь номер места. Если работаешь с заглушкой, удали из описания архива `model.joblib`. Сохрани презентацию, затем выполни последнюю ячейку. Она собирает архив заново из перечисленных файлов, проверяет целостность и выводит состав. Старая копия `data.zip` в текущей папке будет заменена при успешной проверке.

```python
from zipfile import ZipFile, ZIP_DEFLATED
from xml.etree import ElementTree
import re

SLIDES = Path("slides.pptx")
ARCHIVE = Path("data.zip")
files = [Path("app.py"), REQUIREMENTS, SLIDES]
if not DEMO:
    files.append(MODEL)

missing = [str(file.resolve()) for file in files if not file.is_file() or file.stat().st_size == 0]
if missing:
    print("Новый архив не собран. Проверьте файлы и повторите ячейку", missing)
else:
    with ZipFile(SLIDES) as slides:
        pages = [name for name in slides.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", name)]
        pictures = sum(ElementTree.fromstring(slides.read(name)).find(".//{*}blip") is not None for name in pages)
        print("Слайдов", len(pages), "Из них с изображениями", pictures)
        assert len(pages) >= 4, "Добавьте недостающие слайды"
        assert pictures >= 4, "Вставьте изображения на четыре отдельных слайда"

    temp = RESULT / "package.zip"
    with ZipFile(temp, "w", ZIP_DEFLATED) as archive:
        for file in files:
            archive.write(file, arcname=file.name)
    with ZipFile(temp) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == {file.name for file in files}
        print("Состав", archive.namelist())
    temp.replace(ARCHIVE)
    print("Готово", ARCHIVE.resolve(), ARCHIVE.stat().st_size, "байт")
```

> **Проверка.** Убедись, что последняя ячейка вывела «Готово» и актуальный состав. Подсчёт изображений проверяет лишь наличие иллюстраций на отдельных слайдах. Правильность четырёх экранов проверь по таблице в 3.2. Если сработало предупреждение, исправь причину и повтори ячейку. Старый архив может остаться на диске.

> **Проверка.** Распакуй `C/data.zip` в отдельную пустую папку и в ней выполни `python -m streamlit run app.py` в том же окружении. При демонстрации с заглушкой снова включи её в боковой панели. Убедись, что открываются обе страницы, доступно скачивание и презентация читается. Сохрани тетрадку с выводами, убери незаполненные места. Передай `C/data.zip` и `C/Report_12.ipynb`, заменив 12 своим номером.

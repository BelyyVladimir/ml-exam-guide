# Модуль С. Возвраты заказов

> Открой `C/Report_C.ipynb` своего варианта. Сохрани рядом копию со своим номером. Возьми три файла из `B/result`. Входное имя ID и список признаков уже описаны в `fields.json`.

## 3.1. Приложение и проверка прогноза

```python
from pathlib import Path
from shutil import copy
import json
import joblib
import pandas as pd

source = Path("../B/result")
for name in ["model.joblib", "fields.json", "example.csv"]:
    copy(source / name, name)

model = joblib.load("model.joblib")
fields = json.loads(Path("fields.json").read_text(encoding="utf-8"))
print(fields)
print(model.named_steps["model"])
```

> Загружай только свою модель. Если ранее менял В, повтори копирование и перезапусти приложение. Если есть только архив, распакуй его в `B/result`. При отсутствии модели вернись к 2.6. Если билет явно разрешает заглушку, смотри памятку «Другой датасет».

Сначала получу прогноз напрямую. Использую исходные признаки, потому что сохранённая модель сама заполняет пропуски и кодирует категории.

```python
key = fields["key"]
features = fields["numbers"] + fields["categories"]
types = {name: str for name in [key] + fields["categories"]}
example = pd.read_csv("example.csv", dtype=types)
expected = example[[key]].copy()
expected["predict"] = model.predict(example[features])
expected
```

> Сразу после выполнения следующей ячейки в папке С появится `app.py`. Команда `%%writefile` перезаписывает этот файл. Если правишь отдельно, не запускай её повторно. При переносе в обычный файл Python первую строку `%%writefile app.py` убери.
>
> **Если выдали другой датасет**, замени название в `st.title`, описание под ним и правило про отрицательные `days` из А. В `fields.json` уже есть имена из А. Для выходного столбца с другим именем замени `"predict"` и в `expected`, и в `result`. Если требуют `subj_id` вместо `order_id`, переименуй колонку после прогноза в обоих местах.

```python
%%writefile app.py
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
    if "days" in numbers:
        df.loc[df["days"] < 0, "days"] = float("nan")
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
        st.title("Возвраты заказов")
        st.write("По данным на момент покупки модель оценивает, вернут ли заказ. Сумма возврата в расчёт не входит.")
        st.write("Целевое поле", fields["target"])
        st.write("Входные признаки", ", ".join(inputs[1:]))
        algorithm = type(model.named_steps["model"]).__name__
        descriptions = {
            "LogisticRegression": "Модель взвешивает признаки и выбирает наиболее вероятный класс.",
            "DecisionTreeClassifier": "Дерево задаёт вопросы о признаках и выбирает самый частый класс в листе.",
            "RandomForestClassifier": "Лес усредняет вероятности деревьев и выбирает класс с наибольшей вероятностью."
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
```

### Проверка перед показом

```python
from app import predict_csv

actual = predict_csv(Path("example.csv").read_bytes(), model, fields)
pd.testing.assert_frame_equal(actual, expected)
actual
```

> Если показана таблица без ошибки, ID, порядок строк и прогнозы совпали. При исправлении `app.py` перезапусти ядро, чтобы импорт обновился. Для запуска узнай путь к Python и папку тетрадки.

```python
import sys

print(sys.executable)
print(Path.cwd())
```

> В VS Code открой терминал PowerShell в корне репозитория и выполни команду целиком. Если находишься в папке C с активированным окружением, достаточно `python -m streamlit run app.py`. Сочетание Ctrl+C останавливает сервер.
>
> ```powershell
> .\.venv\Scripts\python.exe -m streamlit run variants\classification\C\app.py
> ```
>
> Открой Local URL из терминала. Перейди в «Получить прогноз», выбери запятую для `example.csv` и загрузи файл из своей папки С. Скачай `predictions.csv`. В примере требуется по одной строке на наблюдение, даже если идентификаторы повторяются. В примере заголовок `order_id,predict`. Открой результат в текстовом редакторе и проверь начальные нули в ID.
>
> Для проверки скачанного файла положи его рядом с тетрадкой и выполни дополнительную ячейку.
>
> ```python
> received = pd.read_csv("predictions.csv", dtype={key: str})
> pd.testing.assert_frame_equal(received, expected, check_dtype=False)
> print("Все строки совпали")
> ```

## 3.2. Четыре слайда

| Слайд | Что показать |
|---|---|
| 1. Задача | Страница «О проекте» с входными полями, целью и объяснением выбранной модели |
| 2. Прогноз | Пустая форма с ожидаемым заголовком и выбором разделителя |
| 3. Проверка | Загруженный `example.csv`, число строк, таблица и кнопка скачивания |
| 4. Результат | Открытый `predictions.csv` с обоими заголовками и несколькими строками |

> Для каждого слайда возьми своё окно через Win+Shift+S. Покажи, что один и тот же ID есть на третьем и четвёртом слайдах. Сохрани презентацию как `slides.pptx` рядом с тетрадкой.

## 3.3. Общий вывод и архив

Из 901 строки остались 899 заказов. В обучение попали 719, в тест 180. Сумму возврата исключил, так как при оформлении она ещё неизвестна.

По F1 macro на кросс-валидации выбрал логистическую регрессию. На тесте F1 macro составил 0,7089, ROC-AUC — 0,8357. Модель нашла 25 из 51 возврата, поэтому часть возвратов пропускает.

На 12 заказах из контрольного файла приложение вернуло те же классы, что и прямой вызов модели. Порядок заказов и ведущие нули в идентификаторах сохранены.

> Это пример для тренировочных файлов. Замени размеры, модель, метрики, единицы и заголовки. Если сравнивал загруженный файл, укажи результат проверки. Список версий ниже позволяет воспроизвести окружение приложения.

```python
from importlib.metadata import version

packages = ["pandas", "numpy", "scipy", "scikit-learn", "joblib", "streamlit"]
lines = [f"{name}=={version(name)}" for name in packages]
Path("requirements.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
```

```python
from zipfile import ZipFile, ZIP_DEFLATED

files = ["app.py", "model.joblib", "fields.json", "example.csv", "requirements.txt", "slides.pptx"]
if Path("slides.pptx").is_file():
    with ZipFile("data.zip", "w", ZIP_DEFLATED) as archive:
        for name in files:
            archive.write(name)
        print(archive.namelist())
else:
    print("Сохрани slides.pptx в папке C и повтори ячейку. Архив пока не обновлён.")
```

В архив входят исходный код приложения, модель с предобработкой, описание полей, пример входного файла, список библиотек и презентация.

> Открой архив и проверь все шесть имён. Выполненную тетрадку `Report_12.ipynb` с номером своего места сдавай отдельно. Архивы А, В и С называются одинаково и лежат в разных папках.

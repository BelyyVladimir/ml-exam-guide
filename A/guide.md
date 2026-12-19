# Модуль А. Подготовка данных для определения активности

> **Старт.** Работай в папке `A`. Сохрани копию тетрадки как `Report_12.ipynb`, где вместо 12 стоит номер твоего рабочего места. В соседнюю с `A` папку `input` положи оригиналы файла измерений и файла меток. Файл `data_prep.csv` понадобится только при запасном старте модуля В.

> **Как пользоваться.** Каждый блок Python — одна ячейка Code. Запускай по порядку сочетанием Shift+Enter. Между блоками оставляй в Markdown заголовки, обоснования, таблицы и выводы. Цитаты с подсказками удали перед сдачей. Образцы выводов относятся к выданным CSV на 4 000 строк. Если запустил генератор искусственных данных или получил другой вариант, числа будут другими. Сверяй каждый вывод со своей ячейкой.

> **Маршрут.** Прочитать две таблицы → связать строки → исключить подъём и дубли → разделить людей → обработать пропуски и категории → описать поля → проверить архив. На выходе нужны `Report_12.ipynb` с выполненными ячейками и `data.zip` с четырьмя CSV.

## 1.1. Загрузка и первичная проверка

Цель работы — подготовить данные для определения вида физической активности по измерениям носимых акселерометров. Одна строка соответствует наблюдению за участником. Для одного человека записано несколько наблюдений.

### Шаг 1. Файлы и параметры

> **Что менять.** Если файлы называются иначе, впиши их точные имена в `DATA` и `LABELS`. Если они лежат рядом с тетрадкой, задай `INPUT = Path(".")`. Для другой папки под Windows подойдёт запись вида `Path(r"D:\exam\input")`. Проверь строку заголовков перед выбором разделителя. В тренировочном файле между полями стоит знак `$`.

```python
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

INPUT = Path("../input")
DATA = "data.csv"
LABELS = "labels.csv"
SEP = "$"
SEED = 42
TEST_SIZE = 0.20

print("Рабочая папка:", Path.cwd())
print("Доступные CSV:", sorted(p.name for p in INPUT.glob("*.csv")))
```

> **Проверка.** Рабочая папка должна заканчиваться на `A`. Если видишь корень проекта, открой тетрадку из `A` или выполни в отдельной ячейке `%cd A` один раз. Затем запусти первую ячейку повторно. При пустом списке CSV проверь `INPUT.resolve()` и имена файлов.

```python
data_path = INPUT / DATA
labels_path = INPUT / LABELS
if DATA == "data.csv" and not data_path.is_file():
    data_path = INPUT / "data (2).csv"
if LABELS == "labels.csv" and not labels_path.is_file():
    labels_path = INPUT / "labels (1).csv"

for path in (data_path, labels_path):
    if not path.is_file():
        raise FileNotFoundError(path.resolve())
    with path.open(encoding="utf-8-sig") as file:
        print(path.name, "→", file.readline().strip())
```

> **Проверка.** Должны появиться `time_s$lw_x$lw_y$...` и `activity`. Если есть две версии одного файла, здесь видно, какая выбрана. При несовпадении версий укажи явно пару из одного комплекта. Для заголовка `time_s;lw_x;...` задай `SEP = ";"`, для `time_s,lw_x,...` задай `SEP = ","`. Перезапусти ячейки с самого начала.

### Шаг 2. Содержимое исходных таблиц

```python
raw = pd.read_csv(data_path, sep=SEP, dtype={"subj_id": "string"}, encoding="utf-8-sig", skip_blank_lines=False)
labels = pd.read_csv(labels_path, encoding="utf-8-sig", skip_blank_lines=False)
raw.columns = raw.columns.str.strip()
labels.columns = labels.columns.str.strip()

print("Измерения:", raw.shape, "Метки:", labels.shape)
display(raw.head(3), labels.head(3))
raw.info()
print("Пропусков в измерениях:", raw.isna().sum().sum())
print("Строк с пропусками:", raw.isna().any(axis=1).sum())
```

> **Проверка.** Для этого комплекта ожидаются формы `(4000, 20)` и `(4000, 1)`. Если у измерений один столбец, вернись к разделителю. Если все числа выглядят как строки вида `0,125`, проверь десятичный знак и при необходимости добавь `decimal=","` в чтение измерений. При `UnicodeDecodeError` уточни кодировку исходника и укажи её также в чтении заголовка.

В исходных измерениях 4 000 записей и 20 полей. Пропущено 2 738 значений в 2 009 строках. Удаление всех неполных строк на этом этапе лишило бы набор примерно половины наблюдений.

## 1.2. Структура данных и связь с метками

### Шаг 3. Проверка полей

Для хранения использую `DataFrame`. В нём можно сохранить числовые измерения, текстовые категории, идентификатор участника и целевую метку одной записи. Отдельно задаю группы столбцов, чтобы каждому типу назначить подходящую обработку.

```python
sensors = [f"{place}_{axis}" for place in ["lw", "lh", "la", "ra"] for axis in "xyz"]
continuous = ["time_s", *sensors, "age", "height_in", "weight_lbs"]
binary = ["right_handed"]
categories = ["gender", "race"]
features = continuous + binary + categories
expected = set(features + ["subj_id"])
print("Отсутствуют:", sorted(expected - set(raw.columns)))
print("Дополнительные:", sorted(set(raw.columns) - expected))

assert set(raw.columns) == expected, "Сверь разделитель и названия полей с описанием"
assert list(labels.columns) == ["activity"], "Проверь столбец меток"
assert len(raw) == len(labels) > 0, "Проверь комплект файлов и пустые строки"
display(labels["activity"].value_counts(dropna=False))
```

> **Если имена отличаются.** Например, при столбце `subject` вместо `subj_id` после чтения вставь `raw = raw.rename(columns={"subject": "subj_id"})`. Для метки `label` аналогично используй `labels = labels.rename(columns={"label": "activity"})`. Лишний столбец удаляй только после проверки его смысла. При разных длинах нельзя обрезать длинную таблицу наугад.

### Шаг 4. Объединение в исходном порядке

В файле меток есть только `activity`. Общего ключа нет, поэтому принимаю, что строке измерений соответствует метка с тем же порядковым номером. Равенство длин необходимо, но само по себе этого соответствия не доказывает. Сохраняю пустые строки при чтении, объединяю таблицы до сортировки и отбора наблюдений.

```python
frame = pd.concat([raw.reset_index(drop=True), labels.reset_index(drop=True)], axis=1)
for col in ["subj_id", "activity", *categories]:
    values = frame[col].astype("string").str.strip().replace("", pd.NA)
    if col != "subj_id":
        values = values.str.lower()
    frame[col] = values.astype(object).where(values.notna(), np.nan)

assert frame[["subj_id", "activity"]].notna().all().all(), "Есть пустой ID или метка"
print("Размер:", frame.shape, "Участников:", frame["subj_id"].nunique())
display(frame[["subj_id", "time_s", "activity"]].head())
display(frame["activity"].value_counts(dropna=False))
```

> **Проверка.** Ожидаются 21 поле, 32 разных участника и 5 видов активности. Число участников полного исследования и данной выборки может различаться. Если пропала метка или ID, проверь первую проблемную запись через `frame[frame[["subj_id", "activity"]].isna().any(axis=1)].head()`. Придумывать метку по соседней строке нельзя.

### Шаг 5. Отбор строк по условию п. 1.4

Фиксированные правила отбора применяю до разделения. Они не требуют оценки статистик по наблюдениям. Исключаю только подъём по лестнице. Спуск относится к одному из четырёх классов дальнейшей классификации. Удаляю полные повторы строк с учётом метки. Повторение одного идентификатора ожидаемо, поскольку у каждого участника несколько измерений.

> **Что менять.** Скопируй точную метку подъёма из предыдущей ячейки в `EXCLUDE`. В этих CSV она записана как `ascending stairs`, спуск — `descending stairs`. Если вариант использует другие обозначения, сверь также `KEEP` и названия классов в модуле В. Фильтр по слову `stairs` удалит оба направления.

```python
EXCLUDE = "ascending stairs"
KEEP = {"walking", "driving", "descending stairs", "non-study activity"}

assert EXCLUDE in set(frame["activity"]), "Сверь метку подъёма с value_counts()"
filtered = frame.loc[frame["activity"] != EXCLUDE].copy()
print("Исключено подъёмов:", len(frame) - len(filtered))
print("Лишних полных повторов:", filtered.duplicated().sum())
display(filtered.loc[filtered.duplicated(keep=False), ["subj_id", "time_s", "activity"]].head())
df = filtered.drop_duplicates().reset_index(drop=True)
print("Осталось строк:", len(df))
display(df["activity"].value_counts())
assert set(df["activity"]) == KEEP, "Проверь оставшиеся классы"
assert not df.duplicated().any()
```

Из 4 000 наблюдений исключены 500 случаев подъёма и одна повторная запись о вождении. Осталось 3 499 строк. На ходьбу и прочую активность приходится по 1 000 записей, на вождение — 999, на спуск — 500.

## 1.3. Разделение на обучающую и тестовую выборки

### Шаг 6. Разные участники в train и test

Цель проверки — оценить работу модели на новых людях. При случайном разделении строк измерения одного участника могли бы попасть в обе выборки. Модель могла бы использовать индивидуальные особенности человека, что завысило бы оценку качества. Поэтому единицей разделения служит `subj_id`. Параметр `test_size=0.20` относится к доле участников. Число измерений у разных людей неодинаково, поэтому доля строк может отличаться от 20 %.

```python
splitter = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=SEED)
train_idx, test_idx = next(splitter.split(df, groups=df["subj_id"]))
train = df.iloc[train_idx].reset_index(drop=True)
test = df.iloc[test_idx].reset_index(drop=True)

overlap = set(train["subj_id"]) & set(test["subj_id"])
print("Общих участников:", len(overlap))
for name, part in [("train", train), ("test", test)]:
    print(name, "строк:", len(part), "людей:", part["subj_id"].nunique())
counts = pd.DataFrame({"train": train["activity"].value_counts(), "test": test["activity"].value_counts()})
display(counts, (counts / counts.sum() * 100).round(1))

assert not overlap
assert len(train) + len(test) == len(df)
assert set(train["activity"]) == set(test["activity"]) == KEEP, "В одной выборке отсутствует класс"
```

> **Проверка.** Первая таблица показывает количества, вторая — доли в процентах. Во всех четырёх строках должны быть значения в обеих колонках. При пропавшем классе проверь `pd.crosstab(df["subj_id"], df["activity"])`. Если класс встречается только у одного человека, обеспечить его присутствие в обеих независимых группах невозможно. Для другого варианта можно подобрать разбиение с покрытием классов до обучения и зафиксировать его. Не подбирай `SEED` по качеству модели.

В обучающей выборке 2 725 наблюдений от 25 участников, в тестовой — 774 наблюдения от 7 других участников. Общих участников нет. Во всех выборках представлены четыре класса. Спуск встречается реже других активностей, поэтому при оценке модели важно отдельно проверить его распознавание.

## 1.4. Проверка значений и предобработка

### Шаг 7. Типы данных, пустые поля и невозможные значения

> **Сначала посмотри на значения.** Ускорения могут быть отрицательными или нулевыми. Отрицательный рост, напротив, противоречит смыслу поля. Для числовых полей проверяй единицы и десятичный знак до преобразования. В строках ниже ошибки разбора останавливают выполнение, чтобы случайно не заменить весь столбец медианой.

```python
for col in [*categories, *binary]:
    display(train[col].value_counts(dropna=False))

def check_numbers(part):
    part = part.copy()
    for col in continuous + binary:
        source = part[col].replace(r"^\s*$", np.nan, regex=True)
        values = pd.to_numeric(source, errors="coerce")
        bad = source.notna() & values.isna()
        if bad.any():
            raise ValueError(f"{col}: {source[bad].unique()[:5]}")
        part[col] = values.replace([np.inf, -np.inf], np.nan)
    for col in ["age", "height_in", "weight_lbs"]:
        part.loc[part[col] <= 0, col] = np.nan
    part.loc[part["time_s"] < 0, "time_s"] = np.nan
    part.loc[~part["right_handed"].isin([0, 1]), "right_handed"] = np.nan
    return part

train = check_numbers(train)
test = check_numbers(test)
missing = pd.DataFrame({"train": train.isna().sum(), "test": test.isna().sum()})
missing["train, %"] = (100 * missing["train"] / len(train)).round(2)
missing["test, %"] = (100 * missing["test"] / len(test)).round(2)
display(missing.sort_values("train", ascending=False))
print("Всего пропусков:", train.isna().sum().sum(), test.isna().sum().sum())
assert not train[features].isna().all().any(), "В train есть полностью пустое поле"
```

> **Если встретилось `?`.** Убедись по описанию, что символ означает пропуск. Тогда добавь `na_values=["?"]` в чтение CSV и повтори запуск. Если поле целиком пустое в train, вычислить для него медиану невозможно. Проверь источник и список признаков до продолжения.

В обучающей части осталось 1 868 пропусков, в тестовой — 542. В этом варианте пропуски встречаются в измерениях ускорений, роста и массы. Поля пола и расовой категории содержат соответственно две и три категории. Для признака ведущей руки допустимы 0 и 1.

### Шаг 8. Поиск крайних значений

Для каждого непрерывного признака рассчитываю по train первый и третий квартили. Межквартильный размах равен разности `Q3 − Q1`. Кандидатами на проверку считаю значения ниже `Q1 − 1.5 × IQR` или выше `Q3 + 1.5 × IQR`. Бинарные и категориальные признаки проверяю по перечню допустимых значений.

```python
q1 = train[continuous].quantile(0.25)
q3 = train[continuous].quantile(0.75)
iqr = q3 - q1
low = q1 - 1.5 * iqr
high = q3 + 1.5 * iqr
flags = train[continuous].lt(low) | train[continuous].gt(high)
audit = pd.DataFrame({
    "min": train[continuous].min(), "нижняя граница": low,
    "верхняя граница": high, "max": train[continuous].max(),
    "за границами": flags.sum()
})
display(audit.sort_values("за границами", ascending=False).round(3))
print("Строк с крайними ускорениями:", flags[sensors].any(axis=1).sum())
top = flags.sum().idxmax()
display(train.loc[flags[top], ["activity", "time_s", top]].head())
```

> **Как читать таблицу.** Сумма столбца «за границами» считает отдельные значения. Число строк с хотя бы одним таким ускорением вычисляет `any(axis=1).sum()`. Если несколько осей одновременно выходят за границы, одна запись учитывается один раз.

По правилу IQR в 1 219 обучающих строках есть хотя бы одно крайнее значение ускорения. Наибольшее число отметок у `ra_z` — 425. Резкие движения могут давать кратковременные пики ускорения. Без подтверждённых границ неисправности датчиков удаление этих записей могло бы исказить различия между активностями. Сохраняю их в выборке.

### Шаг 9. Заполнение пропусков, масштабирование и кодирование

| Какие поля | Обработка | Обоснование |
|---|---|---|
| 12 осей, время, возраст, рост, масса | Медиана каждого столбца, затем стандартизация | Медиана слабо зависит от единичных пиков. Стандартизация приводит разные единицы измерения к сопоставимому масштабу. |
| `right_handed` | Самое частое значение | Сохраняются допустимые коды 0 и 1. |
| `gender`, `race` | Самая частая категория, затем One-Hot | У категорий нет естественного порядка. Для каждой известной категории создаётся отдельный индикатор. |
| `subj_id`, `activity` | Хранятся отдельно | ID нужен для группировки, метка — для проверки ответов. Оба исключены из входов преобразования. |

```python
number_steps = Pipeline([
    ("fill", SimpleImputer(strategy="median")),
    ("scale", StandardScaler())
])
category_steps = Pipeline([
    ("fill", SimpleImputer(strategy="most_frequent")),
    ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])
preprocessor = ColumnTransformer([
    ("continuous", number_steps, continuous),
    ("binary", SimpleImputer(strategy="most_frequent"), binary),
    ("categories", category_steps, categories)
], verbose_feature_names_out=False)

train_matrix = preprocessor.fit_transform(train[features])
test_matrix = preprocessor.transform(test[features])
names = preprocessor.get_feature_names_out()
print("Размеры матриц:", train_matrix.shape, test_matrix.shape)
print("Поля после обработки:", names.tolist())
```

> **Запомни.** Внутри `Pipeline` шаги выполняются последовательно. `ColumnTransformer` распределяет столбцы по разным цепочкам. Вызов `fit_transform` запоминает медианы, параметры масштабирования и категории на train, затем преобразует train. Вызов `transform` использует те же параметры на test. Повторное обучение на test приведёт к утечке данных. Неизвестная категория благодаря `handle_unknown="ignore"` получает нули в группе своих индикаторов.

> **Вариант с KNN.** Если по другому билету требуется заполнение по соседям, добавь импорт `from sklearn.impute import KNNImputer`. В `number_steps` поставь сначала `("scale", StandardScaler())`, затем `("fill", KNNImputer(n_neighbors=5))`. Перед поиском соседей признаки приводятся к сопоставимому масштабу. Обнови обоснование в отчёте. В текущем варианте достаточно медианы.

### Шаг 10. Возврат ID и метки, контроль результата

```python
def attach_fields(matrix, original):
    result = pd.DataFrame(matrix, columns=names)
    result.insert(0, "subj_id", original["subj_id"].to_numpy())
    result["activity"] = original["activity"].to_numpy()
    assert len(result) == len(original)
    assert not result.isna().any().any()
    assert np.isfinite(result[names].to_numpy(dtype=float)).all()
    assert result["activity"].tolist() == original["activity"].tolist()
    assert result["subj_id"].tolist() == original["subj_id"].tolist()
    return result

train_prepared = attach_fields(train_matrix, train)
test_prepared = attach_fields(test_matrix, test)
assert train_prepared.columns.equals(test_prepared.columns)
print(train_prepared.shape, test_prepared.shape)
display(train_prepared.head(3))
```

> **Проверка.** В образце получаются матрицы из 22 признаков, затем таблицы из 24 полей с ID и меткой. Если в другом варианте число категорий изменилось, число индикаторов тоже изменится. Главное — одинаковый порядок столбцов в train и test, сохранение числа строк и отсутствие пропусков в подготовленных таблицах.

После обработки получено 22 числовых входных поля. Пропусков и бесконечных значений в подготовленных таблицах нет. Идентификаторы и метки сохранены в исходном порядке соответствующих выборок.

## 1.5. Описание атрибутов и статистики

> **Ячейка Markdown.** Перенеси таблицу целиком, затем сверь её со своими столбцами. Чтобы создать такую ячейку в Jupyter, нажми Esc, затем M. Следующий блок с `describe` оставь в ячейке Code.

| Поле | Смысл и назначение | Единицы или значения |
|---|---|---|
| `time_s` | Время с запуска устройства, положение измерения в записи | с |
| `lw_x` | Ускорение левого запястья по оси X | g |
| `lw_y` | Ускорение левого запястья по оси Y | g |
| `lw_z` | Ускорение левого запястья по оси Z | g |
| `lh_x` | Ускорение левого бедра по оси X | g |
| `lh_y` | Ускорение левого бедра по оси Y | g |
| `lh_z` | Ускорение левого бедра по оси Z | g |
| `la_x` | Ускорение левой лодыжки по оси X | g |
| `la_y` | Ускорение левой лодыжки по оси Y | g |
| `la_z` | Ускорение левой лодыжки по оси Z | g |
| `ra_x` | Ускорение правой лодыжки по оси X | g |
| `ra_y` | Ускорение правой лодыжки по оси Y | g |
| `ra_z` | Ускорение правой лодыжки по оси Z | g |
| `subj_id` | Идентификатор участника для разбиения по людям и привязки прогнозов | строка |
| `gender` | Пол участника | `female` — женский, `male` — мужской |
| `age` | Возраст участника | лет |
| `height_in` | Рост участника | дюймы |
| `weight_lbs` | Масса тела участника | фунты |
| `race` | Расовая категория участника в исходной анкете | `asian`, `black`, `caucasian` |
| `right_handed` | Признак праворукости | 1 — правша, 0 — иначе |
| `activity` | Целевая метка вида активности | `walking` — ходьба, `descending stairs` — спуск по лестнице, `driving` — вождение, `non-study activity` — прочая активность |

Единица g соответствует ускорению 9,80665 м/с². В подготовленной версии непрерывные поля выражены в стандартных отклонениях от среднего train. Значение 1 у каждого из индикаторов обозначает принадлежность соответствующей категории, 0 — её отсутствие.

| Новое поле | Что означает единица |
|---|---|
| `gender_female` | Женский пол |
| `gender_male` | Мужской пол |
| `race_asian` | Категория `asian` исходной анкеты |
| `race_black` | Категория `black` исходной анкеты |
| `race_caucasian` | Категория `caucasian` исходной анкеты |

### Шаг 11. Две таблицы статистик

```python
clean = pd.concat([train, test], ignore_index=True)
prepared = pd.concat([train_prepared, test_prepared], ignore_index=True)
with pd.option_context("display.max_rows", None, "display.max_columns", None):
    print("После отбора, в исходных единицах")
    display(clean.describe(include="all").T)
    print("После заполнения, стандартизации и кодирования")
    display(prepared.describe(include="all").T)
```

> **Как читать результат.** `count` — число непустых значений, `mean` — среднее, `std` — стандартное отклонение, `50%` — медиана. У строковых полей смотри `unique` (сколько разных), `top` (одно из самых частых), `freq` (его частота). Пустая статистика `mean` для текста ожидаема. Среднее после стандартизации близко к нулю на обучающей части, для объединённой таблицы оно может отличаться от нуля.

В наборе 3 499 наблюдений от 32 участников в возрасте от 23 до 54 лет. Медиана возраста по строкам равна 37 годам. Один человек вносит несколько записей, поэтому эти статистики взвешены числом его наблюдений. Во второй таблице `count` равен 3 499 для каждого поля. Объединённые таблицы использованы только для описания данных.

## 1.6. Итоги и архив

### Шаг 12. Создание и проверка `data.zip`

```python
output = Path("result")
output.mkdir(exist_ok=True)
tables = {
    "train.csv": train,
    "test.csv": test,
    "train_prepared.csv": train_prepared,
    "test_prepared.csv": test_prepared
}
with ZipFile("data.zip", "w", compression=ZIP_DEFLATED) as archive:
    for filename, table in tables.items():
        path = output / filename
        table.to_csv(path, index=False, encoding="utf-8")
        archive.write(path, arcname=filename)

with ZipFile("data.zip") as archive:
    assert archive.testzip() is None
    assert set(archive.namelist()) == set(tables)
    for filename, table in tables.items():
        with archive.open(filename) as file:
            saved = pd.read_csv(file, dtype={"subj_id": "string"})
        assert saved.shape == table.shape
        assert saved.columns.equals(table.columns)
        assert saved["activity"].tolist() == table["activity"].tolist()
        assert saved["subj_id"].tolist() == table["subj_id"].tolist()
        print(filename, saved.shape, "пропусков:", saved.isna().sum().sum())
print("Архив:", Path("data.zip").resolve())
```

В модуле подготовлено разбиение по людям для классификации четырёх активностей. Сохранены две версии каждой части. Первая позволяет повторно обучать преобразования внутри кросс-валидации модуля В. Вторая содержит результат предобработки модуля А с параметрами, определёнными на обучающей выборке.

| Файл в `data.zip` | Содержимое | Размер в данном варианте |
|---|---|---|
| `train.csv` | Обучающие наблюдения после отбора и проверки значений, сохранены исходные единицы и пропуски | 2 725 × 21 |
| `test.csv` | Отложенные наблюдения других участников в том же формате | 774 × 21 |
| `train_prepared.csv` | Обучающие наблюдения с заполненными и преобразованными признаками, ID и меткой | 2 725 × 24 |
| `test_prepared.csv` | Отложенные наблюдения после применения того же преобразования, ID и метка | 774 × 24 |

> **Переход к В.** Оставь папку `A/result` на месте. Для модуля В нужны `train.csv` и `test.csv`. В них пропуски сохранены намеренно. Если взять `train_prepared.csv` для подбора параметров, медианы уже будут учитывать и строки, которые должны служить валидационной частью внутри train.

> **Перед сдачей.** Удали подсказки, сверь числа и названия с фактическим выводом. Перезапусти ядро и выполни все ячейки сверху вниз. Сохрани тетрадку с результатами. Проверь номер места в имени и наличие четырёх файлов в архиве. Сдай тетрадку и `A/data.zip` отдельно. Для следующего модуля используй его собственную папку, чтобы не перезаписать архив А.

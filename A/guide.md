# Модуль А. Подготовка данных

> Открой `A/Report_A.ipynb` или начни с пустой тетрадки в папке `A`. На этом этапе нужны два файла из соседней папки `input` — `data.csv` и `labels.csv`. Файл `data_prep.csv` отложи до модуля В.
>
> В тетрадке уже есть примеры выводов для комплекта из 4 000 строк. Если у тебя другой вариант, сверь числа после запуска. Подсказки на сером фоне в отчёт переносить не нужно.

## 1.1. Загрузка данных

```python
import pandas as pd

df = pd.read_csv("../input/data.csv", sep="$")
labels = pd.read_csv("../input/labels.csv")
```

> Если CSV лежат рядом с тетрадкой, убери `../input/`. Если скачал `data (2).csv`, впиши это имя в первую строку с `read_csv`. Чтобы выбрать `sep`, посмотри на первую строку файла в текстовом редакторе. Здесь она начинается с `time_s$lw_x$lw_y`. Если между полями запятая, убери `sep="$"`.

```python
df.head()
```

```python
labels.head()
```

```python
df.shape, labels.shape
```

> Должно получиться `((4000, 20), (4000, 1))`. Если вместо 20 столбцов получился один, проверь разделитель. Если различается число строк, убедись, что оба файла из одного комплекта и ты ещё ничего не удалял.

```python
df.info()
```

```python
df.describe().T
```

```python
labels["activity"].value_counts(dropna=False)
```

В первой таблице 4 000 наблюдений и 20 столбцов. В ней есть показания четырёх датчиков, время измерения и сведения об участниках. Во второй таблице для каждого наблюдения указан один из пяти видов активности.

## 1.2. Объединение таблиц

В `labels.csv` нет идентификатора. Считаю, что строки в обоих файлах идут в одном порядке, и добавляю метки до сортировки и удаления записей.

```python
df["activity"] = labels["activity"].to_numpy()
df[["subj_id", "time_s", "activity"]].head()
```

> `to_numpy()` передаёт значения по порядку. Если длины разные, pandas остановится с ошибкой. Даже при равных длинах важно, чтобы файлы не сортировали по отдельности. Если в другом варианте есть уникальный ключ измерения в обеих таблицах, объединяй по нему. Один `subj_id` для этого не годится, у человека много строк.

```python
df["subj_id"].nunique()
```

Теперь в каждой строке есть и измерения, и ответ. В этой части исследования 32 участника, у каждого несколько записей.

### Отбор наблюдений

По условию пункта 1.4 исключаю подъём по лестнице. Сделаю это до разбиения, чтобы в обе выборки попали только нужные классы.

```python
df = df[df["activity"] != "ascending stairs"]
df.duplicated().sum()
```

> Название класса скопируй из `value_counts()`. Здесь `ascending stairs` — подъём, а `descending stairs` — спуск. Если фильтровать по слову `stairs`, исчезнут оба.

```python
df[df.duplicated(keep=False)]
```

```python
df = df.drop_duplicates()
df["activity"].value_counts()
```

После исключения 500 подъёмов и одного полного повтора осталось 3 499 наблюдений. Вождение встречается 999 раз, ходьба и прочая активность — по 1 000, спуск — 500 раз.

## 1.3. Обучающая и тестовая выборки

Нужно понять, как модель распознаёт движения у новых людей. Если случайно перемешать строки, часть измерений одного человека может попасть и в обучение, и в тест. Поэтому делю данные по `subj_id`. На тест отвожу 20 % участников.

```python
from sklearn.model_selection import GroupShuffleSplit

split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(split.split(df, groups=df["subj_id"]))

train = df.iloc[train_idx].copy()
test = df.iloc[test_idx].copy()
```

> `next` берёт одно разбиение. В `train_idx` и `test_idx` лежат позиции строк, поэтому здесь нужен `iloc`. После удаления дублей номера строк уже могут идти с пропусками.

```python
print(len(train), train["subj_id"].nunique())
print(len(test), test["subj_id"].nunique())
set(train["subj_id"]) & set(test["subj_id"])
```

```python
pd.DataFrame({
    "train": train["activity"].value_counts(),
    "test": test["activity"].value_counts()
})
```

> Последняя строка первой ячейки должна вернуть `set()`. Если внутри есть ID, этот человек попал в обе выборки. Во второй таблице проверь, что у каждого из четырёх классов есть наблюдения с обеих сторон.

В обучающей выборке 2 725 записей от 25 человек, в тестовой — 774 записи от 7 других участников. Общих участников нет. Во всех четырёх классах есть тестовые примеры. Меньше всего их у спуска по лестнице — 92.

## 1.4. Предобработка

### Пропуски

```python
df.isna().sum()
```

```python
df.isna().any(axis=1).sum()
```

```python
print(train.isna().sum().sum(), test.isna().sum().sum())
```

> `isna().sum()` считает пропуски в каждом столбце, а `any(axis=1)` отмечает строки, где пропущено хоть одно значение. Так можно оценить, сколько данных потеряется при `dropna()`.

В train пропущено 1 868 значений, в test — 542. Пропуски есть в показаниях датчиков, росте и массе тела. Из-за одного пустого поля пришлось бы выбросить остальные измерения в строке, поэтому заполню пропуски.

### Категории и диапазоны значений

```python
for col in ["gender", "race", "right_handed"]:
    print(train[col].value_counts(dropna=False))
```

```python
train[["time_s", "age", "height_in", "weight_lbs"]].agg(["min", "max"])
```

Время неотрицательное, возраст, рост и масса положительные. У `right_handed` только два значения, 0 и 1. Оставлю их как есть. Для `gender` и `race` создам отдельные столбцы по категориям, поскольку у них нет естественного порядка.

### Выбросы

```python
num_cols = train.select_dtypes("number").columns.drop("right_handed")
q1 = train[num_cols].quantile(0.25)
q3 = train[num_cols].quantile(0.75)
iqr = q3 - q1
```

```python
outliers = (train[num_cols] < q1 - 1.5 * iqr) | (train[num_cols] > q3 + 1.5 * iqr)
outliers.sum().sort_values(ascending=False)
```

```python
train.loc[outliers["ra_z"], ["time_s", "ra_z", "activity"]].head()
```

> Посмотри, у какого признака самое большое число в первой строке. Если это другая ось, замени оба вхождения `ra_z`. Прежде чем удалять наблюдения, проверь физический смысл величины и единицы измерения.

По правилу межквартильного размаха больше всего крайних значений у правой лодыжки по оси Z — 425. При резком движении ускорение может сильно меняться. Данных о сбоях датчика нет, поэтому эти наблюдения я оставляю.

### Заполнение пропусков и масштабирование

Для каждого числового признака возьму медиану по обучающей выборке. Отдельные пики ускорения слабо влияют на медиану. Затем приведу значения к одному масштабу, чтобы при расчёте расстояний масса в фунтах не перевешивала ускорение в g.

```python
train_prepared = train.copy()
test_prepared = test.copy()

medians = train[num_cols].median()
train_prepared[num_cols] = train[num_cols].fillna(medians)
test_prepared[num_cols] = test[num_cols].fillna(medians)
```

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
train_prepared[num_cols] = scaler.fit_transform(train_prepared[num_cols])
test_prepared[num_cols] = scaler.transform(test_prepared[num_cols])
```

> В обеих строках `fillna` используется одна и та же переменная `medians`. У `scaler` средние и стандартные отклонения тоже определяются только на train. Иначе на подготовку данных повлияет тестовая выборка.

> **Если по билету нужен KNN.** Вместо двух предыдущих ячеек используй этот вариант. Сначала выровняй масштабы, потом ищи соседей. В тексте отчёта тоже замени объяснение про медиану.
>
> ```python
> from sklearn.preprocessing import StandardScaler
> from sklearn.impute import KNNImputer
>
> train_prepared = train.copy()
> test_prepared = test.copy()
> scaler = StandardScaler()
> imputer = KNNImputer(n_neighbors=5)
>
> train_scaled = scaler.fit_transform(train[num_cols])
> test_scaled = scaler.transform(test[num_cols])
> train_prepared[num_cols] = imputer.fit_transform(train_scaled)
> test_prepared[num_cols] = imputer.transform(test_scaled)
> ```

### Кодирование категорий

```python
cat_cols = ["gender", "race"]
train_prepared = pd.get_dummies(train_prepared, columns=cat_cols, dtype=int)
test_prepared = pd.get_dummies(test_prepared, columns=cat_cols, dtype=int)
test_prepared = test_prepared.reindex(columns=train_prepared.columns, fill_value=0)
```

> `get_dummies` создаёт по одному столбцу на категорию. Если в test не встретилась одна из категорий train, `reindex` добавит недостающий столбец с нулями. Категории, встречавшиеся только в test, новых столбцов в итоговой таблице не создадут.

```python
print(train_prepared.shape, test_prepared.shape)
print(train_prepared.isna().sum().sum(), test_prepared.isna().sum().sum())
train_prepared.head()
```

После обработки в каждой таблице 24 столбца. Из них 22 можно использовать как признаки. Ещё два — идентификатор участника и целевая метка. Пропусков не осталось.

## 1.5. Описание признаков и статистика

> Скопируй таблицу в Markdown. Названия сверь с `df.columns`, единицы измерения — с описанием варианта. В этом наборе `lw` означает левое запястье, `lh` — левое бедро, `la` и `ra` — левую и правую лодыжки.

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

### Описательные статистики

```python
df.describe(include="all").T
```

```python
prepared = pd.concat([train_prepared, test_prepared])
prepared.describe(include="all").T
```

> В первой таблице значения даны в исходных единицах. Для возраста прочитай `min`, `50%` и `max`. Во второй посмотри на `count`. Если пропусков больше нет, он одинаковый у всех столбцов.

Возраст участников в выборке — от 23 до 54 лет. Медиана возраста по строкам равна 37 годам. Человек с большим числом измерений встречается в расчёте чаще. В подготовленной таблице у всех столбцов по 3 499 значений.

## 1.6. Итоги и сохранение данных

```python
from pathlib import Path

Path("result").mkdir(exist_ok=True)
train.to_csv("result/train.csv", index=False)
test.to_csv("result/test.csv", index=False)
train_prepared.to_csv("result/train_prepared.csv", index=False)
test_prepared.to_csv("result/test_prepared.csv", index=False)
```

```python
from zipfile import ZipFile, ZIP_DEFLATED

files = ["train.csv", "test.csv", "train_prepared.csv", "test_prepared.csv"]
with ZipFile("data.zip", "w", ZIP_DEFLATED) as archive:
    for name in files:
        archive.write("result/" + name, arcname=name)
```

В архиве `data.zip` четыре файла. В `train.csv` и `test.csv` сохранены данные после отбора строк и разбиения по людям. В `train_prepared.csv` и `test_prepared.csv` пропуски заполнены, числовые признаки стандартизированы, категории заменены индикаторами.

Для кросс-валидации в следующем модуле возьму первую пару файлов. Так на каждом разбиении смогу заново вычислить медианы только по обучающей части.

> Открой `A/data.zip` и проверь четыре имени. Сохрани тетрадку с результатами отдельно, например `A/Report_12.ipynb` для места № 12. Папку `A/result` оставь для модуля В.

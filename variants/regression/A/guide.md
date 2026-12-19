# Модуль А. Срок доставки

> Открой `variants/regression/A/Report_A.ipynb`. Сохрани рядом копию со своим номером. Здесь ответ измеряется в минутах. Если нужно угадать диапазон «быстро / долго», это уже классификация.
>
> Для тренировки один раз выполни в PowerShell из корня проекта следующую команду. Если файлы выданы, положи их в соседнюю с A папку `input` и замени имена в первой ячейке.
>
> ```powershell
> .\.venv\Scripts\python.exe tools\demo_variants.py
> ```

## 1.1. Два файла с общим ключом

```python
import pandas as pd

rides = pd.read_csv("../input/rides.csv", dtype={"ride_id": str})
times = pd.read_csv("../input/times.csv", dtype={"ride_id": str})
display(rides.head(), times.head())
```

```python
key = "ride_id"
target = "minutes"

for table in [rides, times]:
    print(table.shape, table[key].isna().sum(), table[key].duplicated().sum())
```

> Во второй и третьей позициях жди нули. Пустые ключи могут ошибочно совпасть при `merge`. Повтор ключа может означать, что нужен составной ключ, например `on=["device_id", "timestamp"]`. Если на одного клиента приходится много событий и ровно одна строка справочника, используй `validate="many_to_one"`. Проверь смысл этой связи.

```python
df = rides.merge(times[[key, target]], on=key, how="outer", validate="one_to_one", indicator=True)
df["_merge"].value_counts()
```

> `both` означает совпадение. `left_only` — поездка без ответа, `right_only` — ответ без поездки. При неожиданных несовпадениях посмотри `df.loc[df["_merge"] != "both", [key, "_merge"]].head()`. Проверь пробелы, нули в начале и комплект файлов. Если часть строк выдали для прогноза, отложи их отдельно до отбора.

```python
df = df.loc[df["_merge"] == "both"].drop(columns="_merge")
df.head()
```

> **Всё в одной таблице.** Замени предыдущие ячейки раздела 1.1 одним блоком. Имя файла, ключ и ответ подставь свои. Если метки отдельно без ID, бери блок для совпадающего порядка из 1.1 классификации.
>
> ```python
> import pandas as pd
>
> key = "ride_id"
> target = "minutes"
> df = pd.read_csv("../input/data.csv", dtype={key: str})
> df.head()
> ```

Порядок поездок в двух файлах различается. Соединяю расстояния и длительности по номеру поездки. Для обучения беру записи, которым нашлась пара.

## 1.2. Что известно перед выездом

```python
numbers = ["km", "stops"]
categories = ["rain", "vehicle"]
time = "start"

df[time] = pd.to_datetime(df[time], errors="raise")
df[target] = pd.to_numeric(df[target], errors="raise")
df.info()
```

> В `numbers` запиши числа, в `categories` — типы и коды без порядка. Для отсутствующей группы укажи `[]`. Подставь свой столбец времени. В этом примере дождь известен по прогнозу до старта. Фактическое время прибытия и итоговая скорость выдали бы ответ.
>
> Если **даты нет**, убери строки с `time`, в следующей ячейке оставь `subset=[target]` и возьми случайное разбиение из 1.3. Если дата в формате день.месяц.год, укажи `format="%d.%m.%Y"`. Для дробных чисел с запятой укажи `decimal=","` при чтении.

```python
print(df.isna().sum())
print(df.duplicated().sum())
df = df.drop_duplicates().dropna(subset=[target, time]).copy()
df[numbers + [target]].describe().T
```

> Ответ не заполняй средней длительностью. Если в условии исключены отменённые поездки, отфильтруй их по статусу до разбиения. Реальные долгие поездки сохраняй.

## 1.3. Проверка на будущих поездках

Ставлю наблюдения в порядке выезда. Последние 20 % по времени оставляю для проверки. При одинаковом времени старта все поездки на границе отношу к тесту.

```python
df = df.sort_values(time)
border = df[time].iloc[int(len(df) * 0.8)]
train = df[df[time] < border].copy()
test = df[df[time] >= border].copy()

print(train[time].min(), train[time].max())
print(test[time].min(), test[time].max())
```

> Убедись, что конец train раньше начала test. В примере поездки начинаются с интервалом 8 часов, ответ успевает стать известным. Если ответ появляется через несколько дней, отступи от границы на этот срок и оставь такой же зазор в валидации.
>
> **Цена квартиры или другой независимый числовой ответ без времени.** Замени ячейку с сортировкой блоком ниже и в В, 2.4 возьми `KFold`. Не передавай непрерывную цену в `stratify`. Для новых клиентов используй разбиение по группам из 1.3 классификации и `GroupKFold` в В.
>
> ```python
> from sklearn.model_selection import train_test_split
>
> train, test = train_test_split(df, test_size=0.2, random_state=42)
> ```

```python
columns = [key] + numbers + categories + [target]
train = train[columns].copy()
test = test[columns].copy()
print(train.shape, test.shape)
```

Время определяет границу выборок. В модель передаю только длину маршрута, количество остановок, прогноз дождя и вид транспорта.

## 1.4. Пропуски и крайние значения

```python
print(train.isna().sum())
train[numbers + [target]].quantile([0, 0.01, 0.5, 0.99, 1])
```

```python
train.nlargest(5, target)
```

> Сравни самые долгие маршруты с расстоянием и числом остановок. Если физически невозможное значение, например отрицательное расстояние, означает ошибку, замени его в обеих выборках по одному правилу.
>
> ```python
> for part in [train, test]:
>     part.loc[part["km"] < 0, "km"] = float("nan")
> ```

Медиана меньше зависит от крайних значений, чем среднее. Привожу числа к общему масштабу. Пропущенную категорию заменяю самой частой, затем для каждого значения создаю отдельный столбец. Если в тесте встретится новая категория, все её индикаторы будут нулевыми.

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
categorical = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore", sparse_output=False)
)

prep = ColumnTransformer([
    ("num", numeric, numbers),
    ("cat", categorical, categories)
], verbose_feature_names_out=False).set_output(transform="pandas")
```

```python
features = numbers + categories
train_prepared = prep.fit_transform(train[features])
test_prepared = prep.transform(test[features])

print(train_prepared.shape, test_prepared.shape)
print(train_prepared.isna().sum().sum(), test_prepared.isna().sum().sum())
train_prepared.head()
```

> Ожидай одинаковое число столбцов и два нуля. `fit_transform` запоминает медианы, масштаб и категории на train. На test нужен только `transform`. Если в train столбец целиком пуст, убери его из списка в 1.2 и пересчитай. При сотнях тысяч уникальных значений проверь, не включил ли ты ID или свободный текст.

## 1.5. Описание полей и статистика

```python
train.describe(include="all").T
```

```python
train_prepared.describe().T.round(3)
```

| Поле | Смысл и роль |
|---|---|
| ride_id | Номер поездки для соединения и выдачи прогноза |
| start | Дата и время выезда для разделения выборок |
| km | Длина маршрута в километрах |
| stops | Запланированное число остановок |
| rain | Ожидается ли дождь |
| vehicle | Вид транспорта |
| minutes | Фактическая длительность в минутах, целевая величина |

Для всех 720 поездок нашлось время в пути. В обучение вошли 576 ранних поездок, в проверку — 144 поздних. После обработки получено шесть признаков без пропусков.

> Возьми из описания своего набора единицы и момент, когда появляется каждое поле. В выводе сравни медиану и среднее одного признака до стандартизации, отметь диапазон, число пропусков и решение по ним. Для категорий смотри `unique`, `top` и `freq`.

## 1.6. Файлы для сдачи и для В

Сохраняю обе версии выборок. В модуле В буду заново обучать преобразования внутри каждого разбиения. Для этого нужны строки до замены пропусков.

```python
import json
from pathlib import Path

folder = Path("result")
folder.mkdir(exist_ok=True)

fields = {"key": key, "target": target, "numbers": numbers, "categories": categories}
(folder / "fields.json").write_text(json.dumps(fields, ensure_ascii=False, indent=2), encoding="utf-8")

train.to_csv(folder / "train.csv", index=False)
test.to_csv(folder / "test.csv", index=False)
```

```python
for name, raw, ready in [("train", train, train_prepared), ("test", test, test_prepared)]:
    result = pd.concat([raw[[key]], ready, raw[[target]]], axis=1)
    result.to_csv(folder / f"{name}_prepared.csv", index=False)

print(len(train), len(test), train_prepared.shape[1])
```

```python
from zipfile import ZipFile, ZIP_DEFLATED

files = ["train.csv", "test.csv", "train_prepared.csv", "test_prepared.csv"]
with ZipFile("data.zip", "w", ZIP_DEFLATED) as archive:
    for name in files:
        archive.write(folder / name, name)
    print(archive.namelist())
```

В `data.zip` четыре CSV. В `train.csv` и `test.csv` значения в исходных единицах. В файлах с окончанием `_prepared.csv` числа стандартизированы, категории закодированы. В обеих версиях сохранены идентификатор и ответ.

> Сохрани отчёт с выводами. Файл `A/result/fields.json` нужен для В и С, оставь его рядом с CSV. Если А сдаётся только в CSV, служебный JSON в архив не нужен. Если переносишь работу на другой компьютер, перенеси всю папку `result`.

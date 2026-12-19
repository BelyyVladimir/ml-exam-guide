# Модуль А. Возвраты заказов

> Открой `variants/classification/A/Report_A.ipynb` и сохрани рядом копию со своим номером. Пример подходит, когда нужно назвать класс. Даже если ответ записан числами 0, 1, 2, это могут быть коды классов. Сначала прочитай расшифровку.
>
> Для тренировки нужен `orders.csv`. Чтобы получить оба тренировочных комплекта, один раз запусти из корня проекта в PowerShell команду ниже. При работе с выданными файлами пропусти её.
>
> ```powershell
> .\.venv\Scripts\python.exe tools\demo_variants.py
> ```

## 1.1. Чтение одной таблицы

```python
import pandas as pd

df = pd.read_csv("../input/orders.csv", sep=";", decimal=",", na_values=["?"], dtype={"order_id": str})
df.head()
```

> Открой CSV как текст. В `order_id;price;items` поля разделяет `;`. В `1926,50` запятая отделяет дробную часть. `?` означает пропуск. У номера `00001` сохраняю начальные нули. Замени имя файла и ID. Для обычного CSV с запятыми и точкой достаточно следующей строки после импорта.
>
> ```python
> df = pd.read_csv("../input/data.csv", dtype={"id": str})
> ```
>
> Если непонятно, что внутри файла, до `read_csv` прочитай первые две строки. При `UnicodeDecodeError` проверь кодировку и попробуй `encoding="cp1251"` вместо `"utf-8-sig"` в обоих местах.
>
> ```python
> with open("../input/data.csv", encoding="utf-8-sig") as file:
>     print(file.readline())
>     print(file.readline())
> ```

```python
print(df.shape)
print(df.columns.tolist())
df.info()
```

> Если вся шапка стала одним столбцом, исправь `sep`. Для табуляции пиши `sep="\t"`, для доллара `sep="$"`. Если в названиях лишние пробелы, выполни `df.columns = df.columns.str.strip()`.

```python
df["returned"].value_counts(dropna=False)
```

> **Ответ отдельно, без ID.** Вставь следующий блок сразу после чтения признаков, до фильтрации и сортировки. Делай так только при подтверждённом совпадении порядка и количества строк. Само совпадение длин ничего не доказывает.
>
> ```python
> labels = pd.read_csv("../input/labels.csv")
> print(df.shape, labels.shape)
> df["returned"] = labels["returned"].to_numpy()
> ```
>
> **Ответ отдельно, с ключом.** Используй объединение из 1.1 варианта «Регрессия». При одной метке на каждое измерение нужен уникальный ID измерения. ID человека может повторяться.
>
> **Нет ID.** Если условие позволяет нумеровать строки, до удаления и сортировки добавь `df.insert(0, "row_id", range(1, len(df) + 1))`. Запиши `key = "row_id"` в 1.2. В С сохрани эти номера для входных строк. Самодельный номер не подходит для поиска общих людей.

В таблице одна строка описывает заказ. Предсказываю, вернут ли его после покупки. При оформлении уже известны состав, стоимость, канал заказа и обещанный срок доставки.

## 1.2. Поля, пропуски в ответе и дубли

```python
key = "order_id"
target = "returned"
numbers = ["price", "items", "total", "days"]
categories = ["category", "channel"]
```

> **Главное место для замены.** Скопируй названия из `df.columns.tolist()`. В `numbers` включи измерения, в `categories` — типы, регионы и коды без порядка. Пустую группу запиши как `[]`. Убери ключ, ответ и все поля, которые появятся после прогнозируемого события. В В и С имена загрузятся автоматически.
>
> Если код категории выглядит как число, укажи для него `str` при чтении, например `dtype={"order_id": str, "region": str}`. Это сохранит различие между `01` и `1`.

```python
print(df.isna().sum())
print(df.duplicated().sum())
df[df.duplicated(keep=False)].head()
```

```python
df = df.drop_duplicates().dropna(subset=[target]).copy()
print(df[key].isna().sum(), df[key].duplicated().sum())
df[target].value_counts()
```

> Один и тот же заказ с одинаковыми полями записан дважды. При событиях, которые могут повториться законно, сначала разберись, что означает одна строка. Если нужно исключить ровно одну метку, перед делением выполни `df = df[df[target] != "значение из задания"]`. Удалять произвольный класс по аналогии с подъёмом по лестнице нельзя.

Убираю повтор одного заказа и строку без известного ответа. Сумма возврата `refund` известна только после решения покупателя. Если включить её в обучение, модель узнает исход заранее.

```python
df = df[[key] + numbers + categories + [target]].copy()
df[numbers].describe().T
```

## 1.3. Разбиение по классам

Каждый заказ встречается один раз. Для проверки оставляю 20 % заказов. Сохраняю долю возвратов в обеих частях, чтобы редкий класс был представлен и в обучении, и в тесте.

```python
from sklearn.model_selection import train_test_split

train, test = train_test_split(df, test_size=0.2, random_state=42, stratify=df[target])
```

> **Один человек или станок встречается много раз, прогноз нужен для новых объектов.** В 1.2 в качестве `key` возьми ID группы, если он же нужен на выходе. Замени ячейку разбиения следующей. Для отдельного ID строки и группы смотри памятку «Другой датасет». В В обязательно замени и способ валидации в 2.4.
>
> ```python
> from sklearn.model_selection import GroupShuffleSplit
>
> split = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
> left, right = next(split.split(df, groups=df[key]))
> train, test = df.iloc[left], df.iloc[right]
> ```
>
> **Прогноз на будущее.** Сохрани время до сортировки и раздели по дате, как в 1.3 регрессии. В 2.4 возьми `TimeSeriesSplit`. В ранних периодах проверь наличие классов.

```python
train = train.copy()
test = test.copy()
print(set(train[key]) & set(test[key]))
pd.DataFrame({"train": train[target].value_counts(), "test": test[target].value_counts()})
```

> Для независимых ID и для групп жди `set()`. Для каждого класса должны быть строки в обеих колонках. Если у класса одна запись, честно проверить его на независимых данных не получится. Проверь опечатки и пробелы в метках, запроси дополнительные примеры или опиши ограничение.

## 1.4. Числа и категории

```python
print(train.isna().sum())
q1 = train[numbers].quantile(0.25)
q3 = train[numbers].quantile(0.75)
iqr = q3 - q1
((train[numbers] < q1 - 1.5 * iqr) | (train[numbers] > q3 + 1.5 * iqr)).sum()
```

Дорогой заказ возможен. Выход за границы межквартильного интервала сам по себе не доказывает ошибку. Отрицательный срок доставки невозможен, поэтому считаю его пропуском.

```python
for part in [train, test]:
    part.loc[part["days"] < 0, "days"] = float("nan")
```

> Это правило только для `days`. На своём наборе замени его проверкой из описания или пропусти ячейку. Отрицательная температура может быть правильной. Для чисто категориальных данных вместо квартилей посмотри `train[categories].describe().T`.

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
| order_id | Номер заказа для выдачи прогноза |
| price | Цена единицы товара в рублях |
| items | Количество единиц |
| total | Сумма заказа в рублях |
| days | Обещанный срок в днях |
| category | Категория товара |
| channel | Канал оформления заказа |
| returned | Факт возврата, целевой класс |

После удаления одного повтора и строки без ответа осталось 899 заказов. В обучение вошли 719 заказов, в тест 180. В train медианная цена составила 1 120,73 рубля, средняя — 1 378,63 рубля. Верхняя граница достигает 8 433,53 рубля. Для заполнения 24 пропусков цены использую медиану. После обработки получилось девять входных признаков без пропусков.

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

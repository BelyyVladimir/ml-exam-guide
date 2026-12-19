# Модуль В. Сколько минут займёт доставка

> Открой тетрадку в папке `B` того же варианта. Нужны `train.csv`, `test.csv` и `fields.json` из `A/result`. Не смешивай два варианта. При смене данных перезапусти ядро и выполни ячейки сверху.
>
> **Не успел закончить А, но выдали готовые train и test с ответами.** В первом блоке вместо чтения JSON укажи словарь вручную. В двух строках чтения замени `folder` на `Path("../input")`. Укажи имена из готовых таблиц. Если выдали один файл, сначала выполни 1.1–1.3, оставив только нужные поля. Из 1.6 нужна только первая ячейка, которая пишет две выборки и описание полей.
>
> ```python
> fields = {"key": "ride_id", "target": "minutes",
>           "numbers": ["km", "stops"], "categories": ["rain", "vehicle"]}
> ```

## 2.1. Признаки и ответ

```python
import json
from pathlib import Path
import pandas as pd

folder = Path("../A/result")
fields = json.loads((folder / "fields.json").read_text(encoding="utf-8"))
key = fields["key"]
target = fields["target"]
numbers = fields["numbers"]
categories = fields["categories"]
features = numbers + categories
print(key, features, target)
```

```python
types = {name: str for name in [key] + categories}
train = pd.read_csv(folder / "train.csv", dtype=types)
test = pd.read_csv(folder / "test.csv", dtype=types)
X_train, y_train = train[features], train[target]
X_test, y_test = test[features], test[target]
print(X_train.shape, X_test.shape)
train.head()
```

> Убедись, что в `features` нет идентификатора, правильного ответа и полей, известных только после события. Выбирай исходные признаки. В готовых `_prepared.csv` уже использованы все строки train, включая будущие валидационные.

Для линейных зависимостей между признаками использую коэффициент Пирсона. Для монотонных зависимостей сравню ранги по Спирмену и согласованность пар по Кендаллу. Для связи с ответом сопоставлю F-критерий линейной регрессии и взаимную информацию, которая учитывает и нелинейную связь.

## 2.2. Связи между признаками

Для разведочного анализа заполняю пропуски и кодирую категории на обучающей части. Для сравнения моделей в 2.4 повторю обучение этих преобразований внутри каждого разбиения.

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
import matplotlib.pyplot as plt

data = prep.fit_transform(X_train)
data = data.loc[:, data.nunique() > 1]
data.head()
```

```python
import numpy as np

corr = {}
for method in ["pearson", "spearman", "kendall"]:
    matrix = data.corr(method=method)
    upper = np.triu(np.ones(matrix.shape, dtype=bool), k=1)
    corr[method] = matrix.where(upper).stack()

pairs = pd.DataFrame(corr)
pairs = pairs.loc[pairs["spearman"].abs().sort_values(ascending=False).index]
pairs.head(10).round(3)
```

```python
pairs.head(8).plot.barh(figsize=(9, 5), xlim=(-1, 1))
plt.axvline(0, color="black", linewidth=0.8)
plt.tight_layout()
plt.show()
```

> Верхний треугольник исключает повторы и диагональ. Индикаторы двух значений одного поля часто дают −1 по построению. Ищи связь между разными полями. Если всего один меняющийся столбец, пар нет, пропусти построение и поясни это в отчёте. На очень широкой таблице для графика выбери несколько осмысленных признаков до цикла.

```python
train.plot.scatter(x="km", y="stops", alpha=0.4)
plt.show()
```

На длинных маршрутах обычно больше остановок. Коэффициент Спирмена равен 0,778. При одинаковом расстоянии число остановок различается, поэтому оставляю оба поля.

> На своём наборе замени оси парой реальных числовых полей. Сверь направление связи с коэффициентом из таблицы. Для категорий сравни частоты через `pd.crosstab`.

## 2.3. Связь с ответом

```python
from sklearn.feature_selection import f_regression, mutual_info_regression

discrete = [name not in numbers for name in data.columns]
scores = pd.DataFrame(index=data.columns)
scores["F"] = f_regression(data, y_train)[0]
scores["MI"] = mutual_info_regression(data, y_train, discrete_features=discrete, random_state=42)
scores["rank"] = scores[["F", "MI"]].rank(ascending=False).sum(axis=1)
scores = scores.sort_values("rank")
scores.round(3)
```

```python
fig, axes = plt.subplots(1, 2, figsize=(11, 5), layout="constrained")
top = scores.head(8).iloc[::-1]
top["F"].plot.barh(ax=axes[0], title="F")
top["MI"].plot.barh(ax=axes[1], title="Взаимная информация")
plt.show()
```

> У F и взаимной информации разные шкалы. Чтобы оба показателя влияли на результат, складываю места в двух рейтингах. Меньшая сумма лучше. Если бинарные индикаторы дополняют друг друга, обсуди исходный признак один раз. Сравнение показывает связь, но причинность из него не следует.

```python
for name, group in train.groupby("vehicle"):
    plt.scatter(group["km"], group[target], s=12, alpha=0.5, label=name)
plt.xlabel("Расстояние, км")
plt.ylabel("Время, мин")
plt.legend()
plt.show()
```

По обоим показателям лидируют расстояние и число остановок. Время в пути растёт с расстоянием. На длинных маршрутах разница между видами транспорта выражена сильнее.

> Выбери свой числовой признак из рейтинга и признак для группировки. Если все признаки числовые, вместо цикла и легенды используй `plt.scatter(train[numbers[0]], y_train)`. Исправь подписи и единицы.

## 2.4. Три модели и настройка

Сравню линейную регрессию с регуляризацией Ridge, дерево решений и случайный лес. Первая даёт простую зависимость от входов, дерево учитывает пороги, лес усредняет прогнозы многих деревьев. Минимизирую среднюю абсолютную ошибку MAE, чтобы выразить погрешность в минутах.

```python
from sklearn.model_selection import TimeSeriesSplit

cv = TimeSeriesSplit(n_splits=5)
for left, right in cv.split(X_train):
    print(left[0], left[-1], right[0], right[-1])
```

> В каждой строке границы обучения идут раньше границ валидации. Порядок строк из А сохраняется. В примере разные моменты старта. При одинаковых метках времени используй целые периоды, не разрезая один момент между частями. Параметр `gap` задаёт зазор в **строках**. Модель при этом использует уже известные признаки поездки. Для прогноза ряда по его прошлым значениям понадобятся отдельные лаги.
>
> **В А делил независимые объекты случайно.** Замени ячейку с `TimeSeriesSplit` следующим блоком.
>
> ```python
> from sklearn.model_selection import KFold
>
> cv = KFold(n_splits=5, shuffle=True, random_state=42)
> ```
>
> **В А делил по ID группы.** Для пяти частей нужно минимум пять разных групп в train. В `groups` укажи именно тот ID, по которому делил в А.
>
> ```python
> from sklearn.model_selection import GroupKFold
>
> cv = list(GroupKFold(n_splits=5).split(X_train, y_train, groups=train[key]))
> ```

```python
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

models = {
    "Ridge": (Ridge(), {"model__alpha": [0.1, 1, 10]}),
    "DecisionTree": (DecisionTreeRegressor(random_state=42),
                     {"model__max_depth": [4, 8, None], "model__min_samples_leaf": [2, 6]}),
    "RandomForest": (RandomForestRegressor(n_estimators=80, random_state=42),
                     {"model__max_depth": [8, None], "model__min_samples_leaf": [1, 3]})
}
```

> У Ridge большое `alpha` сильнее сдерживает коэффициенты. Для дерева и леса подбираю глубину и минимальное число записей в листе. Поиск максимизирует оценку, поэтому указываю отрицательную MAE. Лучшей будет оценка, ближайшая к нулю. Для отчёта меняю знак обратно.

```python
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

searches = {}
for name, (model, grid) in models.items():
    pipeline = Pipeline([("prep", prep), ("model", model)])
    search = GridSearchCV(pipeline, grid, cv=cv, scoring="neg_mean_absolute_error", error_score="raise")
    search.fit(X_train, y_train)
    searches[name] = search
    print(name, search.best_params_, round(-search.best_score_, 4))
```

> `model__` указывает, к какому шагу относятся параметры. Каждая настройка проходит несколько проверок на валидационных строках внутри train. `GridSearchCV` сам переобучает лучшую конфигурацию на полном train. Отложенная выборка в подборе не участвует.

```python
winner = max(searches, key=lambda name: searches[name].best_score_)
best = searches[winner].best_estimator_
print(winner, searches[winner].best_params_)
```

## 2.5. Оценка на тесте

Проверяю прогноз на поздних поездках. MAE показывает средний размер ошибки. RMSE сильнее реагирует на крупные промахи. Для сравнения с простым решением всем поездкам назначаю медиану времени из train.

```python
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

baseline = np.full(len(y_test), y_train.median())
print("MAE медианы", mean_absolute_error(y_test, baseline))

rows = []
for name, search in searches.items():
    p = search.predict(X_test)
    rows.append({
        "model": name, "params": str(search.best_params_), "cv_mae": -search.best_score_,
        "mae": mean_absolute_error(y_test, p),
        "rmse": root_mean_squared_error(y_test, p),
        "r2": r2_score(y_test, p)
    })

metrics = pd.DataFrame(rows).sort_values("cv_mae")
metrics.round(3)
```

> Меньшая MAE и RMSE лучше. R² ближе к 1 лучше, отрицательное значение возможно, когда прогноз хуже константы, равной среднему теста. Для цен замени минуты на валюту. Метрики F1 и ROC-AUC здесь не подходят.

```python
pred = best.predict(X_test)
errors = pd.DataFrame({key: test[key], "actual": y_test, "predict": pred})
errors["error"] = errors["predict"] - errors["actual"]
errors["abs_error"] = errors["error"].abs()
errors.nlargest(5, "abs_error")
```

```python
fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
axes[0].scatter(y_test, pred, s=12)
bounds = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
axes[0].plot(bounds, bounds, "--", color="grey")
axes[0].set(xlabel="Факт, мин", ylabel="Прогноз, мин")
axes[1].scatter(pred, errors["error"], s=12)
axes[1].axhline(0, color="grey")
axes[1].set(xlabel="Прогноз, мин", ylabel="Прогноз минус факт, мин")
plt.show()
```

> Выше диагонали модель завысила срок, ниже — занизила. Приведи один конкретный промах и сравни MAE победителя с медианой. Если типичны крупные ошибки на длинных поездках, укажи это как ограничение.

У Ridge минимальная MAE на валидации (3,99 мин). На 144 отложенных поездках MAE составила 3,85 мин против 18,56 мин у прогноза по медиане. RMSE равна 4,98 мин, R² равен 0,950. Самый большой промах пришёлся на R0703. Вместо 67,6 минуты модель предсказала 52,2 минуты.

## 2.6. Модель и пример для С

```python
import joblib

result = Path("result")
result.mkdir(exist_ok=True)
joblib.dump(best, result / "model.joblib", compress=3)
loaded = joblib.load(result / "model.joblib")
np.array_equal(loaded.predict(X_test), pred)
```

> Жди `True`. В файле сохранены заполнение пропусков, масштабирование, кодирование и сама модель. Загружай только свою модель в том же окружении.

```python
example = test[[key] + features].head(12)
example.to_csv(result / "example.csv", index=False)
example.head()
```

## 2.7. Отчёт и архив

```python
from zipfile import ZipFile, ZIP_DEFLATED

train.to_csv(result / "train.csv", index=False)
test.to_csv(result / "test.csv", index=False)
metrics.to_csv(result / "metrics.csv", index=False)
answers = test[[key]].copy()
answers["predict"] = pred
answers.to_csv(result / "predictions.csv", index=False)
(result / "fields.json").write_text(json.dumps(fields, ensure_ascii=False, indent=2), encoding="utf-8")
```

```python
files = ["train.csv", "test.csv", "metrics.csv", "predictions.csv",
         "model.joblib", "fields.json", "example.csv"]

with ZipFile("data.zip", "w", ZIP_DEFLATED) as archive:
    for name in files:
        archive.write(result / name, name)
    print(archive.namelist())
```

В архиве находятся выборки train и test, таблица качества `metrics.csv` и прогнозы `predictions.csv`. Для приложения подготовлены обученная модель `model.joblib`, описание полей `fields.json` и пример входных строк `example.csv` без правильных ответов.

> Сохрани графики и фактические выводы в своей тетрадке. Перед переходом в С проверь, что у тебя семь файлов в архиве и три последних есть в `B/result`.
